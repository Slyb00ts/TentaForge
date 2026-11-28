// =============================================================================
// File: rms_norm_vectors.rs
// Description: Writes the PTX of `rms_norm_f32`, deterministic rows (several magnitudes, a width that is not a
//              multiple of 256) and the CPU reference's output. The device harness is
//              `evidence/TF-P02-105/scripts/mma/run_rms_norm.c`, which also checks row invariance.
// Example: cargo run -p tenta-backend-nvidia --example rms_norm_vectors -- <out-dir> [width [rows]]
// =============================================================================

use std::{env, fs, path::PathBuf};

use tenta_backend_nvidia::{
    emitter::kernels::rms_norm::{rms_norm_f32, rms_norm_reference},
    kernel::Target,
};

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

fn main() {
    let args: Vec<String> = env::args().collect();
    let out = PathBuf::from(&args[1]);
    let w: usize = args.get(2).map_or(5120, |s| s.parse().unwrap());
    let rows: usize = args.get(3).map_or(64, |s| s.parse().unwrap());
    fs::create_dir_all(&out).unwrap();
    let kernel = rms_norm_f32(Target::Sm121a).unwrap();
    fs::write(out.join("kernel.ptx"), kernel.image.text()).unwrap();
    println!("fingerprint {}", kernel.descriptor.fingerprint_hex());
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ w as u64);
    let gain: Vec<f32> = (0..w).map(|_| 0.25 + 3.0 * rng.unit()).collect();
    let epsilon = 1e-6f32;
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for r in 0..rows {
        let scale = 2f32.powi((r % 9) as i32 * 2 - 8);
        let row: Vec<f32> = (0..w).map(|_| (rng.unit() * 2.0 - 1.0) * scale).collect();
        y.extend(rms_norm_reference(&row, &gain, epsilon));
        x.extend(row);
    }
    let bytes = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    fs::write(out.join("x.bin"), bytes(&x)).unwrap();
    fs::write(out.join("gain.bin"), bytes(&gain)).unwrap();
    fs::write(out.join("expected.bin"), bytes(&y)).unwrap();
    fs::write(
        out.join("meta.txt"),
        format!("{w} {rows} {}\n", epsilon.to_bits()),
    )
    .unwrap();
    println!("width {w}, {rows} rows");
}
