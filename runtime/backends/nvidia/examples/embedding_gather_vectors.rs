// =============================================================================
// File: embedding_gather_vectors.rs
// Description: Writes the PTX of `embedding_gather_bf16_f32`, a random BF16 table, ids (including repeats and
//              ids at and beyond the vocabulary) and the CPU reference's output. Device harness:
//              `evidence/TF-P02-105/scripts/mma/run_embedding_gather.c`.
// Example: cargo run -p tenta-backend-nvidia --example embedding_gather_vectors -- <out-dir> [width [vocab]]
// =============================================================================

use std::{env, fs, path::PathBuf};

use tenta_backend_nvidia::{
    emitter::kernels::embedding_gather::{embedding_gather_bf16_f32, embedding_gather_reference},
    kernel::Target,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let out = PathBuf::from(&args[1]);
    let w: usize = args.get(2).map_or(5120, |s| s.parse().unwrap());
    let vocab: usize = args.get(3).map_or(4096, |s| s.parse().unwrap());
    fs::create_dir_all(&out).unwrap();
    let kernel = embedding_gather_bf16_f32(Target::Sm121a).unwrap();
    fs::write(out.join("kernel.ptx"), kernel.image.text()).unwrap();
    println!("fingerprint {}", kernel.descriptor.fingerprint_hex());
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let table: Vec<u16> = (0..vocab * w).map(|_| (next() >> 48) as u16).collect();
    let ids: Vec<u32> = (0..64)
        .map(|i| match i {
            5 => vocab as u32,
            9 => u32::MAX,
            12 => 0,
            13 => (vocab - 1) as u32,
            14 => 0,
            _ => (next() % vocab as u64) as u32,
        })
        .collect();
    let expected: Vec<u32> = ids
        .iter()
        .flat_map(|&id| embedding_gather_reference(&table, w, vocab, id as usize))
        .collect();
    let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    fs::write(
        out.join("table.bin"),
        table
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    fs::write(out.join("ids.bin"), words(&ids)).unwrap();
    fs::write(out.join("expected.bin"), words(&expected)).unwrap();
    fs::write(out.join("meta.txt"), format!("{w} {vocab} {}\n", ids.len())).unwrap();
}
