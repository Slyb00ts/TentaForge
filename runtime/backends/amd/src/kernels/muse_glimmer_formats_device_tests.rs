// =============================================================================
// File: muse_glimmer_formats_device_tests.rs
// Description: A diagnostic for Muse Glimmer 1.5 30B's weight format on the R9700 (TF-P02-141): every weight-matrix product AMD has, timed at the model's planes on one card and at a tensor pair's shares, at one row, sixteen rows and a 2,048-token prompt in waves of 512, so a decode step and a prompt pass can be priced per format. Opens /dev/kfd on card 0 and is ignored by the gate; never a gate result.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib muse_glimmer_formats -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What it prices.** The text model's matrices (`decisions/ADR-0016-amendment-2026-12-19-muse-glimmer-text.md`):
//! query, key, value and gate read one input, so they are one plane of 4,096 + 256 + 256 + 4,096 rows; the attention's
//! output 4,096 → 6,656; gate and up one plane of 2 × 19,968 rows; down 19,968 → 6,656; the untied head 202,048 rows,
//! padded to whole 128-row groups as a resident plane is. A tensor pair's rank holds half of every plane but the head
//! (rows of the first and third, columns of the second and fourth; the head whole on every rank).
//!
//! **The roads** (synthetic bytes: a product's time does not read its values):
//! - `q4k-step`: `Q4_K` exact (`product::q4k_step_product`), the registry's weights; one row runs the 16-token tile.
//! - `q4k-mixed`: `Q4_K` on the mixed engine's `gemm_q4` (`d` and `dmin` rounded to half).
//! - `q4k-int8`: `Q4_K` over the release's per-token INT8 activations (`q4k_int8::q4k_int8_product`, ADR-0050
//!   amendment of 2026-12-19), the activations' quantization counted; one row runs the 16-token tile;
//!   `q4k-int8-product` the product alone.
//! - `q4_0`: `Q4_0` exact; `q4_0-w4a8` its prompt product over E4M3 activations (`gemma4::q4_0_w4a8_dispatch`), with
//!   the quantization's two dispatches.
//! - `mxfp4`: MXFP4 exact; `mxfp4-w4a8` its prompt product (`product::w4a8_product`) and `mxfp4-w4a8n` its narrow
//!   decode product (`product::narrow_w4a8_product`), the codes' quantization not counted.
//! - `q8_0`: `Q8_0` exact.
//! - `fp8`: the FP8 channel product (`fp8_channel`), its activation's quantization counted (the rewrite's dispatch).
//!
//! Each plane is uploaded in as many copies as make 768 MB (at most eight), and a plan runs every copy in turn, so a
//! plane is read from memory, not from the card's cache; the best of five submissions after a warm one, divided by the
//! copies. Prints one line a road and plane: microseconds at 1 and 16 rows and milliseconds for the 2,048-token prompt.

use super::fp8_channel::{CodeRegion, rewrite, scratch_bytes};
use super::gemma4::{fp8_quantize, q4_0_w4a8_dispatch, q4_0_w4a8_split_bytes};
use super::product::{
    Product, matrix_product, narrow_w4a8_product, narrow_w4a8_references, q4k_step_product,
    w4a8_product, w4a8_references,
};
use super::program::Dispatch;
use super::q4k_int8::{
    Int8Activations, q4k_int8_activation_bytes, q4k_int8_product, q4k_int8_quantize,
};
use super::qwen::DispatchRunner;
use super::resident::{Kind, Plane, row_major};
use super::schedule::W4A8_QUANTIZE_PARTS;
use crate::memory::MemoryBuffer;
use tenta_execution_artifact::AffineResident;

/// A prompt's tokens and the wave a lone prompt's pass runs them in.
const PROMPT: usize = 2_048;
const WAVE: usize = 512;
/// Bytes of copies a plane is uploaded in, so a plan reads memory, not the card's 64 MB cache.
const COPY_BYTES: usize = 768 << 20;

/// (name, rows, columns): one card's planes, then a tensor pair's rank's shares.
const PLANES: [(&str, usize, usize); 10] = [
    ("qkvg", 8_704, 6_656),
    ("o", 6_656, 4_096),
    ("gate_up", 39_936, 6_656),
    ("down", 6_656, 19_968),
    ("head", 202_112, 6_656),
    ("tp2 qkvg", 4_352, 6_656),
    ("tp2 o", 6_656, 2_048),
    ("tp2 gate_up", 19_968, 6_656),
    ("tp2 down (39 steps)", 6_656, 9_984),
    ("tp2 down (40 steps)", 6_656, 10_240),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Road {
    Q4kStep,
    Q4kMixed,
    Q4kInt8,
    Q4kInt8Product,
    Q40,
    Q40W4a8,
    Mxfp4,
    Mxfp4W4a8,
    Mxfp4W4a8Narrow,
    Q8,
    Fp8,
    Affine64,
    Affine64W4a8,
    Affine128,
    Nvfp4,
}

impl Road {
    const ALL: [Self; 15] = [
        Self::Q4kStep,
        Self::Q4kMixed,
        Self::Q4kInt8,
        Self::Q4kInt8Product,
        Self::Q40,
        Self::Q40W4a8,
        Self::Mxfp4,
        Self::Mxfp4W4a8,
        Self::Mxfp4W4a8Narrow,
        Self::Q8,
        Self::Fp8,
        Self::Affine64,
        Self::Affine64W4a8,
        Self::Affine128,
        Self::Nvfp4,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Q4kStep => "q4k-step",
            Self::Q4kMixed => "q4k-mixed",
            Self::Q4kInt8 => "q4k-int8",
            Self::Q4kInt8Product => "q4k-int8-product",
            Self::Q40 => "q4_0",
            Self::Q40W4a8 => "q4_0-w4a8",
            Self::Mxfp4 => "mxfp4",
            Self::Mxfp4W4a8 => "mxfp4-w4a8",
            Self::Mxfp4W4a8Narrow => "mxfp4-w4a8n",
            Self::Q8 => "q8_0",
            Self::Fp8 => "fp8",
            Self::Affine64 => "affine64",
            Self::Affine64W4a8 => "affine64-w4a8",
            Self::Affine128 => "affine128",
            Self::Nvfp4 => "nvfp4",
        }
    }

    fn kind(self) -> Kind {
        match self {
            Self::Q4kStep | Self::Q4kMixed | Self::Q4kInt8 | Self::Q4kInt8Product => Kind::Q4,
            Self::Q40 | Self::Q40W4a8 => Kind::Q40,
            Self::Mxfp4 | Self::Mxfp4W4a8 | Self::Mxfp4W4a8Narrow => Kind::Mxfp4,
            Self::Q8 => Kind::Q8,
            Self::Fp8 => Kind::Fp8,
            Self::Affine64 | Self::Affine64W4a8 => {
                Kind::Affine(AffineResident::new(4, 64).expect("MLX's setting"))
            }
            Self::Affine128 => Kind::Affine(AffineResident::new(4, 128).expect("MLX's setting")),
            Self::Nvfp4 => Kind::Nvfp4,
        }
    }

    /// Whether the road answers a pass of `tokens` (one, sixteen, or a prompt's wave).
    const fn runs(self, tokens: usize) -> bool {
        match self {
            Self::Q40W4a8 | Self::Mxfp4W4a8 | Self::Affine64W4a8 => tokens >= 256,
            Self::Mxfp4W4a8Narrow => tokens <= 16,
            _ => true,
        }
    }
}

fn plane_of(road: Road, rows: usize, columns: usize) -> Plane {
    let mut plane = row_major(0, rows, columns, road.kind());
    plane.group_shift = 5;
    if road == Road::Fp8 {
        // the record: codes in 32-row groups, then a scale a row
        plane.bytes = rows * columns + 4 * rows;
    }
    plane
}

/// Bytes that make no NaN-free promise: a product's time does not read its values.
fn bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8 & 0x77
        })
        .collect()
}

fn upload(runner: &DispatchRunner, content: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(content.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, content).expect("written");
    buffer
}

fn zeros(runner: &DispatchRunner, count: usize) -> MemoryBuffer {
    upload(runner, &vec![0; count.max(4)])
}

/// The scratch every road's pass reads or writes beside the plane.
struct Scratch {
    tile: MemoryBuffer,
    /// The tokens as `f32` rows, the INT8 quantizer's input.
    rows: MemoryBuffer,
    output: MemoryBuffer,
    codes: MemoryBuffer,
    scales: MemoryBuffer,
    maxima: MemoryBuffer,
    references: MemoryBuffer,
    fp8: MemoryBuffer,
    fp8_bytes: u64,
    split: MemoryBuffer,
    sums: MemoryBuffer,
}

fn product(plane: Plane, weights: u64, s: &Scratch, tokens: usize) -> Dispatch {
    matrix_product(Product {
        plane,
        weights,
        scales: 0,
        output: s.output.va(),
        activation: s.tile.va(),
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })
    .expect("an admitted product")
}

/// One pass of `tokens` over one copy of the plane: its dispatches, the quantization a road needs counted in.
fn pass(road: Road, plane: Plane, weights: u64, s: &Scratch, tokens: usize) -> Vec<Dispatch> {
    let columns = plane.columns;
    match road {
        Road::Q4kStep => vec![
            q4k_step_product(plane, weights, s.output.va(), s.tile.va(), tokens.max(16))
                .expect("a Q4_K step product"),
        ],
        Road::Q4kInt8 | Road::Q4kInt8Product => {
            let live = tokens;
            let tokens = tokens.max(16);
            let activations = Int8Activations {
                codes: s.codes.va(),
                scales: s.scales.va(),
                sums: s.sums.va(),
            };
            let mut plan: Vec<Dispatch> = if road == Road::Q4kInt8 {
                vec![
                    q4k_int8_quantize(s.rows.va(), activations, (columns, 0), tokens)
                        .expect("an admitted quantizer"),
                ]
            } else {
                Vec::new()
            };
            plan.push(
                q4k_int8_product(plane, weights, s.output.va(), activations, (tokens, live))
                    .expect("a whole plane"),
            );
            plan
        }
        Road::Q40W4a8 | Road::Affine64W4a8 => {
            let mut plan: Vec<Dispatch> = fp8_quantize(
                s.tile.va(),
                (s.maxima.va(), s.codes.va(), s.scales.va()),
                columns,
                tokens,
            )
            .into();
            plan.push(
                q4_0_w4a8_dispatch(
                    plane,
                    weights,
                    s.output.va(),
                    (s.codes.va(), s.scales.va()),
                    Some(&s.split),
                    tokens,
                )
                .expect("a whole plane"),
            );
            plan
        }
        Road::Mxfp4W4a8 => {
            let mut plan: Vec<Dispatch> = fp8_quantize(
                s.tile.va(),
                (s.maxima.va(), s.codes.va(), s.scales.va()),
                columns,
                tokens,
            )
            .into();
            let half = product(plane, weights, s, tokens);
            plan.push(
                w4a8_product(&half, s.codes.va(), s.scales.va(), s.references.va())
                    .expect("the W4A8 product"),
            );
            plan
        }
        Road::Mxfp4W4a8Narrow => {
            let half = product(plane, weights, s, tokens.max(16));
            vec![
                narrow_w4a8_product(&half, s.codes.va(), s.scales.va(), s.references.va())
                    .expect("the narrow W4A8 product"),
            ]
        }
        Road::Fp8 => {
            let tokens = if tokens == 1 { 1 } else { tokens.max(16) };
            let mut plan = vec![product(plane, weights, s, tokens)];
            rewrite(
                &mut plan,
                &[CodeRegion {
                    address: s.fp8.va(),
                    bytes: s.fp8_bytes,
                }],
            )
            .expect("the activation's quantization");
            plan
        }
        _ => {
            let tokens = if tokens == 1 { 1 } else { tokens.max(16) };
            vec![product(plane, weights, s, tokens)]
        }
    }
}

/// The references a W4A8 road reads, written once a plane.
fn references(road: Road, plane: Plane, weights: u64, s: &Scratch) -> Option<Dispatch> {
    match road {
        Road::Mxfp4W4a8 => w4a8_references(&product(plane, weights, s, WAVE), s.references.va()),
        Road::Mxfp4W4a8Narrow => {
            narrow_w4a8_references(&product(plane, weights, s, 16), s.references.va())
        }
        _ => None,
    }
}

fn best(runner: &mut DispatchRunner, plan: &[Dispatch]) -> Result<f64, std::io::Error> {
    runner.submit(plan)?;
    let mut best = f64::MAX;
    for _ in 0..5 {
        best = best.min(runner.submit(plan)?.as_secs_f64());
    }
    Ok(best)
}

/// **Every product road at Muse Glimmer's planes** (a diagnostic, never a gate): microseconds a plane at one row and
/// at sixteen rows, milliseconds for a 2,048-token prompt in waves of 512, or `-` where the road does not answer.
#[test]
#[ignore = "opens /dev/kfd: the R9700 card 0, under the card's lock; a diagnostic"]
fn muse_glimmer_formats_timed() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let widest_rows = PLANES.iter().map(|p| p.1).max().unwrap_or(0);
    let widest_columns = PLANES.iter().map(|p| p.2).max().unwrap_or(0);
    let fp8_bytes = scratch_bytes(WAVE, widest_columns);
    let split_bytes = PLANES
        .iter()
        .map(|&(_, rows, columns)| q4_0_w4a8_split_bytes(rows, columns / 256, WAVE))
        .max()
        .unwrap_or(0);
    let scratch = Scratch {
        tile: upload(
            &runner,
            &[0x00_u8, 0x2c]
                .iter()
                .copied()
                .cycle()
                .take(WAVE * widest_columns * 2)
                .collect::<Vec<u8>>(),
        ),
        rows: upload(
            &runner,
            &(0..WAVE * widest_columns)
                .flat_map(|_| 0.0625_f32.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
        output: zeros(&runner, WAVE * widest_rows * 4),
        codes: upload(&runner, &vec![0x38; WAVE * widest_columns]),
        scales: upload(
            &runner,
            &(0..WAVE)
                .flat_map(|_| (1.0_f32 / 64.0).to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
        maxima: zeros(&runner, WAVE * W4A8_QUANTIZE_PARTS * 4),
        references: zeros(&runner, widest_rows),
        fp8: zeros(&runner, fp8_bytes as usize),
        fp8_bytes,
        split: zeros(&runner, split_bytes.max(4096)),
        sums: zeros(&runner, q4k_int8_activation_bytes(widest_columns, WAVE)[2]),
    };
    for road in Road::ALL {
        for (name, rows, columns) in PLANES {
            let plane = plane_of(road, rows, columns);
            let copies = (COPY_BYTES / plane.bytes).clamp(1, 8);
            let layers: Vec<MemoryBuffer> = (0..copies)
                .map(|copy| upload(&runner, &bytes(plane.bytes, 0x4d47 + copy as u64)))
                .collect();
            let mut line = format!(
                "muse_glimmer_formats road={} plane=\"{name}\" rows={rows} columns={columns} copies={copies}",
                road.name()
            );
            let mut refused = None;
            for layer in &layers {
                if let Some(dispatch) = references(road, plane, layer.va(), &scratch)
                    && let Err(error) = runner.submit(&[dispatch])
                {
                    refused = Some(error.to_string());
                }
            }
            for tokens in [1_usize, 16, PROMPT] {
                let label = if tokens == PROMPT {
                    "prompt_ms".to_owned()
                } else {
                    format!("t{tokens}_us")
                };
                if !road.runs(if tokens == PROMPT { WAVE } else { tokens }) || refused.is_some() {
                    line.push_str(&format!(" {label}=-"));
                    continue;
                }
                let waves = if tokens == PROMPT { PROMPT / WAVE } else { 1 };
                let width = if tokens == PROMPT { WAVE } else { tokens };
                let plan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut plan = Vec::new();
                    for layer in &layers {
                        for _ in 0..waves {
                            plan.extend(pass(road, plane, layer.va(), &scratch, width));
                        }
                    }
                    plan
                }));
                let Ok(plan) = plan else {
                    line.push_str(&format!(" {label}=refused"));
                    continue;
                };
                match best(&mut runner, &plan) {
                    Ok(seconds) => {
                        let one = seconds / copies as f64;
                        if tokens == PROMPT {
                            line.push_str(&format!(" {label}={:.3}", one * 1e3));
                        } else {
                            line.push_str(&format!(" {label}={:.1}", one * 1e6));
                        }
                    }
                    Err(error) => line.push_str(&format!(" {label}=error({error})")),
                }
            }
            if let Some(error) = refused {
                line.push_str(&format!(" references_refused=({error})"));
            }
            println!("{line} (diagnostic)");
        }
    }
}
