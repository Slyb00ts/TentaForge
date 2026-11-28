// =============================================================================
// File: argmax_vectors.rs
// Description: Cases for `argmax_f32` for `run_cases.c`: vocabulary-sized rows (248,320) with random values, exact
//              ties across threads, NaNs, -inf rows and an all-NaN row; run whole and as other widths/orders.
// Example: cargo run -p tenta-backend-nvidia --example argmax_vectors -- <out-dir> [vocab]
// =============================================================================

#[path = "common/cases.rs"]
mod cases;

use cases::{Cases, u32s, words};
use tenta_backend_nvidia::{
    emitter::kernels::argmax::{argmax_f32, argmax_reference},
    kernel::Target,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let vocab: usize = args.get(2).map_or(248_320, |s| s.parse().unwrap());
    let kernel = argmax_f32(Target::Sm121a).unwrap();
    let mut c = Cases::new(&args[1], &kernel.descriptor.name, kernel.image.text());
    let m = 64usize;
    let mut state = 0x0bad_cafe_f00d_1234u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut x: Vec<f32> = (0..m * vocab)
        .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 10.0)
        .collect();
    for r in 0..m {
        let row = &mut x[r * vocab..(r + 1) * vocab];
        match r % 8 {
            1 => {
                // the maximum repeated in four different threads and warps
                for at in [7, 1030, 5000, vocab - 1] {
                    row[at] = 50.0;
                }
            }
            2 => row[(next() % vocab as u64) as usize] = f32::NAN,
            3 => row.fill(f32::NEG_INFINITY),
            4 => row.fill(f32::NAN),
            5 => {
                row.fill(-1.0);
                row[vocab - 1] = -0.5;
            }
            6 => row[0] = 99.0,
            _ => {}
        }
    }
    let expected: Vec<u32> = (0..m)
        .map(|r| argmax_reference(&x[r * vocab..(r + 1) * vocab]))
        .collect();
    let orders: [(&str, Vec<usize>); 6] = [
        ("m64", (0..64).collect()),
        ("m1", vec![1]),
        ("m8", (0..8).collect()),
        ("m17_reversed", (0..17).rev().collect()),
        ("m32", (10..42).collect()),
        (
            "m64_permuted",
            (0..64).map(|i| (i * 37 + 11) % 64).collect(),
        ),
    ];
    for (label, used) in orders {
        let rows: Vec<f32> = used
            .iter()
            .flat_map(|&r| x[r * vocab..(r + 1) * vocab].to_vec())
            .collect();
        let want: Vec<u32> = used.iter().map(|&r| expected[r]).collect();
        c.begin(label, [used.len() as u32, 1, 1], [1024, 1, 1], 0);
        c.input(&words(&rows));
        c.output(&u32s(&want));
        c.u32(vocab as u32);
        c.end();
    }
    c.finish();
}
