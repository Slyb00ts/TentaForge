// =============================================================================
// File: mxfp4_quantize_vectors.rs
// Description: Writes the PTX of `mxfp4_quantize_f32` and a deterministic input with its expected output
//              from Quark's reference (`tenta_reference::mxfp4`): random blocks over many magnitudes, blocks
//              of exact rounding ties and of the values just beside them, all-zero, subnormal, huge and
//              negative-zero blocks. The GPU harness is `evidence/TF-P02-105/scripts/mma/run_mxfp4_quantize.c`.
// Example: cargo run -p tenta-backend-nvidia --example mxfp4_quantize_vectors -- <out-dir> [rows]
// =============================================================================

use std::{env, fs, path::PathBuf};

use tenta_backend_nvidia::{emitter::kernels::mxfp4_quantize::mxfp4_quantize_f32, kernel::Target};
use tenta_reference::mxfp4::{E2M1_MAGNITUDES, quark_e2m1_round, quark_even_scale};

struct Rng(u64);
impl Rng {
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

fn code_of(value: f32) -> u8 {
    let magnitude = E2M1_MAGNITUDES
        .iter()
        .position(|&m| m == value.abs())
        .unwrap();
    u8::try_from(magnitude).unwrap() | if value < 0.0 { 8 } else { 0 }
}

fn next_up(v: f32) -> f32 {
    f32::from_bits(v.to_bits() + 1)
}
fn next_down(v: f32) -> f32 {
    if v == 0.0 {
        -f32::from_bits(1)
    } else {
        f32::from_bits(v.to_bits() - 1)
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out = PathBuf::from(&args[1]);
    let random_rows: usize = args.get(2).map_or(512, |s| s.parse().unwrap());
    fs::create_dir_all(&out).unwrap();
    let kernel = mxfp4_quantize_f32(Target::Sm121a).unwrap();
    fs::write(out.join("kernel.ptx"), kernel.image.text()).unwrap();
    println!("fingerprint {}", kernel.descriptor.fingerprint_hex());

    // Rows of 1,024 elements = 32 blocks. Block kinds: random over magnitudes 2^-20..2^20, ties, specials.
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let k = 1024usize;
    let mut blocks: Vec<[f32; 32]> = Vec::new();
    for _ in 0..random_rows * (k / 32) {
        let magnitude = (2.0f32).powi((rng.next() % 41) as i32 - 20);
        let mut b = [0f32; 32];
        for v in &mut b {
            let u = (rng.unit() + rng.unit() + rng.unit() - 1.5) * 2.0;
            *v = u
                * magnitude
                * if rng.next().is_multiple_of(53) {
                    8.0
                } else {
                    1.0
                };
        }
        blocks.push(b);
    }
    // Ties and their neighbours at scale 1 (amax 6.0 -> rounded 4.0 -> scale 2^0), both signs.
    let ties = [
        0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, 7.0,
        100.0,
    ];
    let mut probe: Vec<f32> = Vec::new();
    for t in ties {
        for v in [t, next_up(t), next_down(t)] {
            probe.push(v);
            probe.push(-v);
        }
    }
    for scale_exp in [-10, -1, 0, 1, 13] {
        let s = (2.0f32).powi(scale_exp);
        for chunk in probe.chunks(31) {
            let mut b = [0f32; 32];
            b[0] = 6.0 * s;
            for (i, v) in chunk.iter().enumerate() {
                b[i + 1] = v * s;
            }
            blocks.push(b);
        }
    }
    blocks.push([0.0; 32]); // all zero
    blocks.push([-0.0; 32]); // negative zeros
    blocks.push([1e-40; 32]); // subnormal
    let mut sub = [0f32; 32];
    sub[3] = 5e-39;
    sub[7] = -1.2e-38;
    blocks.push(sub);
    blocks.push([3.0e38; 32]); // largest range
    let mut big = [1.0f32; 32];
    big[0] = f32::MAX;
    blocks.push(big);
    let mut edge = [0f32; 32];
    edge[0] = f32::from_bits(0x7f7f_ffff); // amax rounds up into the infinity exponent
    edge[1] = 1.0e30;
    blocks.push(edge);
    while !blocks.len().is_multiple_of(k / 32) {
        blocks.push([0.5; 32]);
    }
    let rows = blocks.len() / (k / 32);

    let (mut input, mut data, mut scales) = (Vec::new(), Vec::new(), Vec::new());
    for block in &blocks {
        input.extend(block.iter().flat_map(|v| v.to_le_bytes()));
        let amax = block.iter().fold(0f32, |a, v| a.max(v.abs()));
        let scale = quark_even_scale(amax);
        scales.push(u8::try_from(scale.to_bits() >> 23).unwrap());
        let codes: Vec<u8> = block
            .iter()
            .map(|&v| {
                let q = quark_e2m1_round(v / scale);
                code_of(if q == 0.0 { 0.0 } else { q })
            })
            .collect();
        for j in 0..16 {
            data.push(codes[j] | (codes[j + 16] << 4));
        }
    }
    for (name, bytes) in [
        ("x.bin", &input),
        ("expected_data.bin", &data),
        ("expected_scale.bin", &scales),
    ] {
        fs::write(out.join(name), bytes).unwrap();
    }
    fs::write(out.join("meta.txt"), format!("{k} {rows}\n")).unwrap();
    println!("k={k} rows={rows} blocks={}", blocks.len());
}
