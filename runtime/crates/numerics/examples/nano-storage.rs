// =============================================================================
// File: nano-storage.rs
// Description: Emit a finite binary16 decoder sweep and deterministic Nano rows.
// Example: cargo run --release -p tenta-numerics --example nano-storage > rows.bin
// =============================================================================
use std::io::{self, Write};
use tenta_numerics::nano_cache::*;
fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for code in 0..=u16::MAX {
        let mut row = [0; 1152];
        row[..2].copy_from_slice(&code.to_le_bytes());
        let x = read_mtp(&row).map(|a| a[0].to_bits()).unwrap_or(u32::MAX);
        out.write_all(&x.to_le_bytes()).unwrap();
    }
    let mut seed = 0x93230a20u32;
    for _ in 0..1024 {
        let row = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let exponent = 94 + ((seed >> 23) % 48);
            f32::from_bits((seed & 0x807fffff) | (exponent << 23))
        });
        out.write_all(&target_row(&row).unwrap()).unwrap();
        out.write_all(&mtp_row(&row).unwrap()).unwrap();
    }
}
