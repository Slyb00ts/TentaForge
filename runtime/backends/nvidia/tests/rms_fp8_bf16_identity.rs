// =============================================================================
// File: rms_fp8_bf16_identity.rs
// Description: The fused norm of a mixer of mixed kinds, `rms_fp8_quantize_bf16_f32` and its add form, against the
//              four kernels it replaces run one after another (`residual_add_f32`, `rms_norm_f32`,
//              `fp8_quantize_f32`, `round_rows_bf16`): the summed residual written back, the normed row in BF16,
//              the E4M3 codes and the row scales, bit for bit, on the card's own architecture. Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --test rms_fp8_bf16_identity -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::{bf16_gemm, elementwise, q8_gemm, rms_norm};
use tenta_backend_nvidia::emitter::{EmitError, PtxKernel};
use tenta_backend_nvidia::kernel::Target;

/// The card's own architecture: the fused kernel is held to that architecture's three kernels, never across.
fn target_of(card: &Card) -> Target {
    match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 6) => Target::Sm86,
        (8, 9) => Target::Sm89,
        other => panic!("no kernels for compute capability {other:?}"),
    }
}

fn load(card: &Arc<Card>, kernel: Result<PtxKernel, EmitError>) -> (Arc<LoadedModule>, Function) {
    let kernel = kernel.expect("the kernel is emitted");
    let module = card.load_ptx(kernel.image.text()).expect("the module");
    let function = module
        .function(&kernel.descriptor.name)
        .expect("the function");
    (module, function)
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read(buffer: &DeviceBuffer) -> Vec<u8> {
    let mut host = vec![0_u8; buffer.len()];
    buffer.read(&mut host).expect("read");
    host
}

/// **The fused kernel's four outputs are the four kernels' one after another, bit for bit**: the residual written
/// back (`x + add`), the normed row rounded to BF16 (`round_rows_bf16` of `rms_norm_f32`'s row), the E4M3 codes and
/// the scale a row. Random rows of every width the engines
/// norm and of row counts at and around a launch's edges (1, 2, 3, 31 to 33, 255 to 257, 1,023, 1,024), with and
/// without the add, with rows of zeros (the scale's floor), a `NaN`, infinities, a value near the largest
/// magnitude and a column of subnormal normed values among them: a `NaN` element answers a `NaN` normed row and its codes as the separate quantiser forms
/// them, never a number (its BF16 the rounding's `NaN`).
///
/// **Mutation.** Store the normed element after it is divided by the row's scale: the BF16 row differs. Round it
/// toward zero (`cvt.rz`): the BF16 row differs. Take the row's peak before the gain: the scales differ.
#[test]
#[ignore = "opens card 0"]
fn the_fused_norm_writing_its_bf16_row_equals_add_norm_quantiser_and_rounding() {
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let t = target_of(&card);
    let (_a, add_kernel) = load(&card, elementwise::residual_add_f32(t));
    let (_b, norm) = load(&card, rms_norm::rms_norm_f32(t));
    let (_c, quantiser) = load(&card, q8_gemm::fp8_quantize_f32(t));
    let (_r, round) = load(&card, bf16_gemm::round_rows_bf16(t));
    let (_d, fused) = load(&card, rms_norm::rms_fp8_quantize_bf16_f32(t, false));
    let (_e, fused_add) = load(&card, rms_norm::rms_fp8_quantize_bf16_f32(t, true));
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let eps_bits = 1e-6_f32.to_bits();
    let mut compared = 0_usize;
    for w in [256_u32, 1_024, 2_560, 4_096, 5_120, 8_192] {
        for rows in [1_u32, 2, 3, 31, 32, 33, 255, 256, 257, 1_023, 1_024] {
            for specials in [false, true] {
                let n = (rows * w) as usize;
                let mut values = |scale: f32| -> Vec<f32> {
                    let mut v: Vec<f32> = (0..n)
                        .map(|_| ((next() >> 40) as f32 / (1_u64 << 24) as f32 - 0.5) * scale)
                        .collect();
                    if specials {
                        // the first row all zeros (the scale's floor); then, where there are rows for them, a NaN,
                        // an infinity, a negative infinity and a value near the largest magnitude, each in its own row
                        v.iter_mut().take(w as usize).for_each(|x| *x = 0.0);
                        let row = |r: usize| (r % rows as usize) * w as usize;
                        if rows > 1 {
                            v[row(1) + 3] = f32::NAN;
                        }
                        if rows > 2 {
                            v[row(2) + 11] = f32::INFINITY;
                        }
                        if rows > 3 {
                            v[row(3) + 7] = f32::NEG_INFINITY;
                        }
                        if rows > 4 {
                            v[row(4) + 5] = -3.0e30;
                        }
                    }
                    v
                };
                let x_h = values(8.0);
                let mut add_h = values(3.0);
                if specials {
                    // the zero row stays zero through the add
                    add_h.iter_mut().take(w as usize).for_each(|x| *x = 0.0);
                }
                let mut gain_h: Vec<f32> = (0..w)
                    .map(|_| (next() >> 40) as f32 / (1_u64 << 24) as f32 * 2.0)
                    .collect();
                if specials {
                    // a column whose normed values are subnormal in every row (neither rounding flushes them)
                    gain_h[13] = 1.0e-39;
                }
                let upload = |v: &[f32]| -> DeviceBuffer {
                    let buffer = card.alloc(v.len() * 4).expect("a buffer");
                    buffer.write(&bytes(v)).expect("written");
                    buffer
                };
                let (add, gain) = (upload(&add_h), upload(&gain_h));
                let norm_cfg = rms_norm::launch_config(rows).expect("the norm's launch");
                let add_cfg = elementwise::launch_config(rows * w).expect("the add's launch");
                let quant_cfg =
                    q8_gemm::fp8_quantize_launch_config(w, rows).expect("the quantiser's launch");
                for residual in [false, true] {
                    // the four kernels, as the engine ran them
                    let x = upload(&x_h);
                    let y = card.alloc(n * 4).expect("a buffer");
                    let y16 = card.alloc(n * 2).expect("a buffer");
                    let codes = card.alloc(n).expect("a buffer");
                    let scales = card.alloc(rows as usize * 4).expect("a buffer");
                    for buffer in [&y, &y16, &codes, &scales] {
                        buffer.fill(0xa5).expect("filled");
                    }
                    if residual {
                        add_kernel
                            .launch(
                                add_cfg.grid,
                                add_cfg.block,
                                0,
                                &[
                                    Arg::Ptr(&x),
                                    Arg::Ptr(&add),
                                    Arg::Ptr(&x),
                                    Arg::U32(rows * w),
                                ],
                                None,
                            )
                            .expect("the add");
                    }
                    norm.launch(
                        norm_cfg.grid,
                        norm_cfg.block,
                        0,
                        &[
                            Arg::Ptr(&x),
                            Arg::Ptr(&gain),
                            Arg::Ptr(&y),
                            Arg::U32(w),
                            Arg::U32(eps_bits),
                        ],
                        None,
                    )
                    .expect("the norm");
                    quantiser
                        .launch(
                            quant_cfg.grid,
                            quant_cfg.block,
                            0,
                            &[
                                Arg::Ptr(&y),
                                Arg::Ptr(&codes),
                                Arg::Ptr(&scales),
                                Arg::U32(w),
                                Arg::U32(rows),
                            ],
                            None,
                        )
                        .expect("the quantiser");
                    let pairs = rows * w / 2;
                    let round_cfg =
                        bf16_gemm::round_rows_launch_config(pairs).expect("the rounding's launch");
                    round
                        .launch(
                            round_cfg.grid,
                            round_cfg.block,
                            0,
                            &[Arg::Ptr(&y), Arg::Ptr(&y16), Arg::U32(pairs)],
                            None,
                        )
                        .expect("the rounding");
                    // the fused kernel
                    let fx = upload(&x_h);
                    let fy = card.alloc(n * 2).expect("a buffer");
                    let fcodes = card.alloc(n).expect("a buffer");
                    let fscales = card.alloc(rows as usize * 4).expect("a buffer");
                    for buffer in [&fy, &fcodes, &fscales] {
                        buffer.fill(0x5a).expect("filled");
                    }
                    let mut arguments = vec![Arg::Ptr(&fx)];
                    if residual {
                        arguments.push(Arg::Ptr(&add));
                    }
                    arguments.extend([
                        Arg::Ptr(&gain),
                        Arg::Ptr(&fcodes),
                        Arg::Ptr(&fscales),
                        Arg::Ptr(&fy),
                        Arg::U32(w),
                        Arg::U32(eps_bits),
                    ]);
                    let kernel = if residual { &fused_add } else { &fused };
                    kernel
                        .launch(norm_cfg.grid, norm_cfg.block, 0, &arguments, None)
                        .expect("the fused kernel");
                    card.synchronize().expect("the card's wait");
                    for (name, got, want) in [
                        ("the residual written back", read(&fx), read(&x)),
                        ("the BF16 row", read(&fy), read(&y16)),
                        ("the codes", read(&fcodes), read(&codes)),
                        ("the scales", read(&fscales), read(&scales)),
                    ] {
                        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                        assert_eq!(
                            differing,
                            0,
                            "rows={rows} w={w} specials={specials} residual={residual}: {name} differs in \
                             {differing} of {} bytes",
                            want.len()
                        );
                    }
                    if specials && rows > 1 {
                        let normed = read(&fy);
                        let at = (w as usize + 3) * 2;
                        let bits = u16::from_le_bytes(normed[at..at + 2].try_into().unwrap());
                        let value = f32::from_bits(u32::from(bits) << 16);
                        assert!(value.is_nan(), "a NaN element's BF16 value is {value}");
                    }
                    compared += 1;
                }
            }
        }
    }
    eprintln!(
        "{compared} cases: the fused kernel's four outputs equal the four kernels' bit for bit"
    );
}
