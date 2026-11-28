// =============================================================================
// File: rotary_vectors.rs
// Description: Cases for `rotary_f32` for `run_cases.c`: example full-attention shapes (24 heads of 256 with 64 rotated; not read from the model file) (the same kernel serves 4 key
//              heads), 64 tokens at scattered positions, run whole and as other widths/orders.
// Example: cargo run -p tenta-backend-nvidia --example rotary_vectors -- <out-dir> [heads [head_dim [rotary_dim]]]
// =============================================================================

#[path = "common/cases.rs"]
mod cases;

use cases::{Cases, u32s, words};
use tenta_backend_nvidia::{
    emitter::kernels::rotary::{rotary_f32, rotary_reference, rotary_table},
    kernel::Target,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize, d: usize| args.get(i).map_or(d, |s| s.parse().unwrap());
    let (heads, head_dim, rotary) = (num(2, 24), num(3, 256), num(4, 64));
    let half = rotary / 2;
    let kernel = rotary_f32(Target::Sm121a).unwrap();
    let mut c = Cases::new(&args[1], &kernel.descriptor.name, kernel.image.text());
    let m = 64usize;
    let (cos, sin) = rotary_table(10_000_000.0, rotary, 4096);
    let mut state = 0xdead_beef_1234_5678u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let positions: Vec<u32> = (0..m)
        .map(|i| {
            if i < 3 {
                i as u32
            } else {
                (next() % 4096) as u32
            }
        })
        .collect();
    let x: Vec<f32> = (0..m * heads * head_dim)
        .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 4.0)
        .collect();
    let mut expected = x.clone();
    for (t, &position) in positions.iter().enumerate() {
        let p = position as usize;
        for h in 0..heads {
            let o = (t * heads + h) * head_dim;
            rotary_reference(
                &mut expected[o..o + head_dim],
                &cos[p * half..(p + 1) * half],
                &sin[p * half..(p + 1) * half],
            );
        }
    }
    let row = heads * head_dim;
    let orders: [(&str, Vec<usize>); 6] = [
        ("m64", (0..64).collect()),
        ("m1", vec![5]),
        ("m8", (8..16).collect()),
        ("m17_reversed", (0..17).rev().collect()),
        ("m32", (10..42).collect()),
        (
            "m64_permuted",
            (0..64).map(|i| (i * 37 + 11) % 64).collect(),
        ),
    ];
    for (label, used) in orders {
        let pick = |v: &[f32]| {
            used.iter()
                .flat_map(|&t| v[t * row..(t + 1) * row].to_vec())
                .collect::<Vec<f32>>()
        };
        let pos: Vec<u32> = used.iter().map(|&t| positions[t]).collect();
        let threads = used.len() * heads * half;
        c.begin(
            label,
            [(threads as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        );
        c.in_out(&words(&pick(&x)), &words(&pick(&expected)));
        c.input(&words(&cos));
        c.input(&words(&sin));
        c.input(&u32s(&pos));
        c.u32(heads as u32);
        c.u32(head_dim as u32);
        c.u32(half as u32);
        c.u32(used.len() as u32);
        c.end();
    }
    c.finish();
}
