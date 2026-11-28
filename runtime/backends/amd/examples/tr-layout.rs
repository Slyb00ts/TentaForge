// =============================================================================
// File: tr-layout.rs
// Description: Confirms on hardware that one gfx1201 transposed load yields a matrix-instruction operand of a transposed value tile, for the addresses derived from the measured lane mapping.
// Example: cargo run -p tenta-backend-amd --features amd --example tr-layout
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::wmma::NativeTrProbeRunner;

/// Values per row of the source, matching the key and value cache stride.
const STRIDE: usize = 1_024;
const TILE: usize = 16;

fn main() -> io::Result<()> {
    // Each entry encodes its own coordinates, so a misplaced value names its origin.
    let mut values = vec![0u16; TILE * STRIDE];
    for row in 0..TILE {
        for column in 0..TILE {
            values[row * STRIDE + column] = (row * 16 + column) as u16;
        }
    }
    let mut runner = NativeTrProbeRunner::new()?;
    let observed = runner.run(&values, STRIDE)?;
    let mut mismatches = 0;
    for lane in 0..32 {
        for element in 0..8 {
            let expected = ((8 * (lane / 16) + element) * 16 + lane % 16) as u16;
            if observed[lane * 8 + element] != expected {
                if mismatches < 4 {
                    println!(
                        "tr_layout lane={lane} element={element} observed={} expected={expected}",
                        observed[lane * 8 + element]
                    );
                }
                mismatches += 1;
            }
        }
    }
    println!("tr_layout instruction=global_load_tr_b128 mismatches={mismatches}");
    if mismatches != 0 {
        return Err(io::Error::other(
            "the transposed load does not place a transposed tile in the operand layout",
        ));
    }
    Ok(())
}
