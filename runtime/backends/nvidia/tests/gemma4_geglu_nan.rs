// =============================================================================
// File: gemma4_geglu_nan.rs
// Description: Gemma 4's GeGLU kernel (`gemma4_geglu_f32`, `gelu_tanh(gate) * up` through `emit_gelu` and `emit_exp`)
//              carries a NaN gate to its own element, and to the NaN scale byte of its own MXFP4 block, while every
//              other element and block keeps the bits of a run with no NaN. Hardware, run by hand.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test gemma4_geglu_nan -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver};
use tenta_backend_nvidia::emitter::kernels::gemma4_kernels::{self as gemma4, ActivationBlocks};
use tenta_backend_nvidia::kernel::Target;

const WIDTH: u32 = 64;
const ROWS: u32 = 2;
/// The gate element made NaN: row 1, column 40 (row 1's second 32-element block).
const NAN_AT: usize = WIDTH as usize + 40;

fn upload(card: &Arc<Card>, data: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(data.len().max(16)).expect("a buffer");
    buffer.write(data).expect("write");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The kernel's `(x_codes, x_blocks)` bytes over `gate` and `up` in `form`.
fn geglu(card: &Arc<Card>, form: ActivationBlocks, gate: &[f32], up: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let target = Target::of_capability(card.info().compute_capability).expect("a target");
    let kernel = gemma4::gemma4_geglu_f32(target, form).expect("the kernel is emitted");
    let module = card.load_ptx(kernel.image.text()).expect("the module");
    let function = module
        .function(&kernel.descriptor.name)
        .expect("the function");
    let (a, b) = (upload(card, &floats(gate)), upload(card, &floats(up)));
    let elements = (WIDTH * ROWS) as usize;
    let (codes_bytes, blocks_bytes) = match form {
        ActivationBlocks::F32 => (elements * 4, 16),
        ActivationBlocks::Mxfp4 => (elements / 2, elements / 32),
        _ => panic!("the test reads the f32 and MXFP4 forms"),
    };
    let codes = upload(card, &vec![0_u8; codes_bytes]);
    let blocks = upload(card, &vec![0_u8; blocks_bytes]);
    let config = gemma4::geglu_launch_config(WIDTH, ROWS, WIDTH, WIDTH).expect("a launch");
    function
        .launch(
            config.grid,
            config.block,
            0,
            &[
                Arg::Ptr(&a),
                Arg::Ptr(&b),
                Arg::Ptr(&codes),
                Arg::Ptr(&blocks),
                Arg::U32(WIDTH),
                Arg::U32(WIDTH),
                Arg::U32(WIDTH),
                Arg::U32(ROWS),
            ],
            None,
        )
        .expect("the launch");
    card.synchronize().expect("the card");
    let (mut got_codes, mut got_blocks) = (vec![0_u8; codes_bytes], vec![0_u8; blocks_bytes]);
    codes.read(&mut got_codes).expect("read");
    blocks.read(&mut got_blocks).expect("read");
    (got_codes, got_blocks)
}

/// **A NaN gate reaches its own element and block, and nothing else moves** (the review of 33c92fefb's follow-up: its
/// `emit_exp` keeps a NaN where it clamped, and the GeGLU reaches it through `emit_gelu`). Gates over [-12, 12] (both
/// ends of the exponent's old clamp), up rows of mixed sign; one gate made NaN. The `f32` form answers NaN at that
/// element and every other element the clean run's bits; the MXFP4 form answers its block the E8M0 NaN byte and every
/// other block's codes and scale the clean run's bytes.
///
/// The NaN reaches its element through the gate's own factor of `x * (1 + tanh(...))`: with `emit_exp`'s NaN guard
/// dropped this test still passes (measured on sm_86), so the guard moved the GeGLU's PTX, not its answer.
///
/// **Mutation.** Take the MXFP4 quantiser's block `amax` with `max.f32` in place of `max.NaN.f32` (its first butterfly
/// step): the NaN gate's block takes scale byte 130, a number (measured).
#[test]
#[ignore = "opens card 0"]
fn a_nan_gate_reaches_its_own_element_and_block_alone() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let elements = (WIDTH * ROWS) as usize;
    let gate: Vec<f32> = (0..elements)
        .map(|i| -12.0 + 24.0 * i as f32 / (elements - 1) as f32)
        .collect();
    let up: Vec<f32> = (0..elements)
        .map(|i| {
            if i % 3 == 0 {
                -0.75
            } else {
                1.25 + i as f32 / 64.0
            }
        })
        .collect();
    let mut poisoned = gate.clone();
    poisoned[NAN_AT] = f32::NAN;

    let (clean, _) = geglu(&card, ActivationBlocks::F32, &gate, &up);
    let (dirty, _) = geglu(&card, ActivationBlocks::F32, &poisoned, &up);
    let value =
        |bytes: &[u8], i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    for i in 0..elements {
        assert!(
            value(&clean, i).is_finite(),
            "the clean element {i} is finite"
        );
        if i == NAN_AT {
            assert!(value(&dirty, i).is_nan(), "the NaN gate's element is NaN");
        } else {
            assert_eq!(
                value(&dirty, i).to_bits(),
                value(&clean, i).to_bits(),
                "element {i} keeps its bits"
            );
        }
    }

    let (clean_codes, clean_scales) = geglu(&card, ActivationBlocks::Mxfp4, &gate, &up);
    let (dirty_codes, dirty_scales) = geglu(&card, ActivationBlocks::Mxfp4, &poisoned, &up);
    let nan_block = NAN_AT / 32;
    for block in 0..elements / 32 {
        if block == nan_block {
            assert_eq!(
                dirty_scales[block], 0xff,
                "the NaN gate's block takes the E8M0 NaN byte"
            );
        } else {
            assert_ne!(
                clean_scales[block], 0xff,
                "a clean block's scale is a number"
            );
            assert_eq!(
                dirty_scales[block], clean_scales[block],
                "block {block} keeps its scale"
            );
            assert_eq!(
                dirty_codes[block * 16..block * 16 + 16],
                clean_codes[block * 16..block * 16 + 16],
                "block {block} keeps its codes"
            );
        }
    }
    println!(
        "a NaN gate: its element NaN, its MXFP4 block's scale 0xff; every other element and block the clean bits"
    );
}
