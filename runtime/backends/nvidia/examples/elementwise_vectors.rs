// =============================================================================
// File: elementwise_vectors.rs
// Description: Cases for `silu_gate_f32` and `residual_add_f32` (selected by the first argument) for the generic
//              device harness `run_cases.c`: random values over many magnitudes plus zeros, +-inf-free extremes
//              and values beyond the exp clamps, run whole and as other widths/orders of the same rows.
// Example: cargo run -p tenta-backend-nvidia --example elementwise_vectors -- silu|add <out-dir>
// =============================================================================

#[path = "common/cases.rs"]
mod cases;

use cases::{Cases, words};
use tenta_backend_nvidia::{
    emitter::kernels::elementwise::{
        residual_add_f32, sigmoid_mul_f32, sigmoid_mul_reference, silu_gate_f32,
        silu_gate_reference,
    },
    kernel::Target,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let silu = args[1] == "silu";
    let sigmoid = args[1] == "sigmoid";
    let kernel = if silu {
        silu_gate_f32(Target::Sm121a)
    } else if sigmoid {
        sigmoid_mul_f32(Target::Sm121a)
    } else {
        residual_add_f32(Target::Sm121a)
    }
    .unwrap();
    let mut c = Cases::new(&args[2], &kernel.descriptor.name, kernel.image.text());
    let (rows, w) = (64usize, 5120usize);
    let mut state = 0x1234_5678_9abc_def1u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut value = || {
        let r = next();
        let m = (r >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        match r % 64 {
            0 => 0.0,
            1 => -0.0,
            2 => 120.0,
            3 => -120.0,
            _ => m * 2f32.powi((r >> 8) as i32 % 12),
        }
    };
    let a: Vec<f32> = (0..rows * w).map(|_| value()).collect();
    let b: Vec<f32> = (0..rows * w).map(|_| value()).collect();
    let want = |i: usize| {
        if silu {
            silu_gate_reference(a[i], b[i])
        } else if sigmoid {
            sigmoid_mul_reference(a[i], b[i])
        } else {
            a[i] + b[i]
        }
    };
    let expected: Vec<f32> = (0..rows * w).map(want).collect();
    let orders: [(&str, Vec<usize>); 6] = [
        ("m64", (0..64).collect()),
        ("m1", vec![0]),
        ("m8", (0..8).collect()),
        ("m17_reversed", (0..17).rev().collect()),
        ("m32", (10..42).collect()),
        (
            "m64_permuted",
            (0..64).map(|i| (i * 37 + 11) % 64).collect(),
        ),
    ];
    for (label, rows_used) in orders {
        let n = rows_used.len() * w;
        let pick = |v: &[f32]| {
            rows_used
                .iter()
                .flat_map(|&r| v[r * w..(r + 1) * w].to_vec())
                .collect::<Vec<f32>>()
        };
        c.begin(label, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0);
        c.input(&words(&pick(&a)));
        c.input(&words(&pick(&b)));
        c.output(&words(&pick(&expected)));
        c.u32(n as u32);
        c.end();
    }
    c.finish();
}
