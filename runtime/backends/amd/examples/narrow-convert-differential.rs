// =============================================================================
// File: narrow-convert-differential.rs
// Description: What this board's narrow-type sequences answer, against the reference in `tenta-state`: the two eight-bit float converts over every value they name and the midpoints between them, and the four-bit unpack over all sixteen of its codes.
// Example: cargo run --release -p tenta-backend-amd --features amd --example narrow-convert-differential
// =============================================================================

//! **The reference is a claim and this is the fact.** `TF-P02-067` wrote `e4m3` and `e5m2` by
//! exhaustive search of each format's own table with ties to the even code, which cannot be wrong
//! about a boundary — but a cache holds what the *hardware* wrote, so where the two disagree it is
//! the reference that has to move.
//!
//! What is swept, and why these and not a random spread: every value each format can name, so the
//! exact codes are hit; the midpoint between every adjacent pair, so every tie is hit; and a
//! quarter and three quarters of the way between them, so the two directions of rounding are hit
//! either side of each tie. A random spread would miss precisely the boundaries a rounding rule is
//! made of.

use std::io;
use tenta_backend_amd::kernels::wmma::{NativeFp4ProbeRunner, NativeFp8ProbeRunner};
use tenta_state::encoding::codec::{
    e2m1_to_f32, e4m3_from_f32, e4m3_to_f32, e5m2_from_f32, e5m2_to_f32,
};

/// Every value a format names, and the quarter, half and three-quarter points between each adjacent
/// pair of them.
fn sweep(decode: impl Fn(u8) -> Option<f32>) -> Vec<f32> {
    let mut named: Vec<f32> = (0u8..=255)
        .filter_map(&decode)
        .filter(|value| value.is_finite())
        .collect();
    named.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    named.dedup();
    let mut values = Vec::with_capacity(named.len() * 4);
    for pair in named.windows(2) {
        let (low, high) = (pair[0], pair[1]);
        values.push(low);
        for part in [0.25f32, 0.5, 0.75] {
            values.push(low + (high - low) * part);
        }
    }
    if let Some(last) = named.last() {
        values.push(*last);
    }
    while values.len() % 64 != 0 {
        values.push(0.0);
    }
    values
}

fn main() -> io::Result<()> {
    let mut runner = NativeFp8ProbeRunner::new()?;
    let mut held = true;
    for (name, values, reference, decode) in [
        (
            "e4m3",
            sweep(e4m3_to_f32),
            e4m3_from_f32 as fn(f32) -> u8,
            e4m3_to_f32 as fn(u8) -> Option<f32>,
        ),
        ("e5m2", sweep(e5m2_to_f32), e5m2_from_f32, e5m2_to_f32),
    ] {
        let device = runner.run(&values)?;
        let mut disagreements = 0usize;
        let mut first: Option<(f32, u8, u8)> = None;
        for (value, codes) in values.iter().copied().zip(device.iter().copied()) {
            let got = if name == "e4m3" { codes.0 } else { codes.1 };
            let want = reference(value);
            if got != want {
                disagreements += 1;
                if first.is_none() {
                    first = Some((value, want, got));
                }
            }
        }
        println!(
            "fp8_convert format={name} values={} disagreements={disagreements}",
            values.len()
        );
        if let Some((value, want, got)) = first {
            println!(
                "fp8_convert format={name} first_disagreement value={value:e} \
                 reference={want:#04x}({:?}) device={got:#04x}({:?})",
                decode(want),
                decode(got)
            );
        }
        held &= disagreements == 0;
    }
    // **The four-bit unpack, all sixteen codes of it.** There is no convert for `e2m1` on this
    // board, so what is being checked is a sequence of shifts and a select rather than one
    // instruction — and the whole format fits in one dword and a half, so this is exhaustive rather
    // than swept.
    let mut fp4 = NativeFp4ProbeRunner::new()?;
    let mut packed = vec![0u32; NativeFp4ProbeRunner::DWORDS];
    // Codes zero to seven in the first dword, eight to fifteen in the second, low nibble first.
    for (index, slot) in packed.iter_mut().take(2).enumerate() {
        let mut word = 0u32;
        for nibble in 0..8u32 {
            word |= (index as u32 * 8 + nibble) << (nibble * 4);
        }
        *slot = word;
    }
    let unpacked = fp4.run(&packed)?;
    let mut fp4_disagreements = 0usize;
    for code in 0u8..16 {
        let want = e2m1_to_f32(code);
        let got = unpacked.get(code as usize).copied().unwrap_or(f32::NAN);
        // The sign of a zero is part of the answer: a cache that lost it would have lost a bit the
        // format spends on it.
        let same = got.to_bits() == want.to_bits();
        if !same {
            fp4_disagreements += 1;
            println!("fp4_unpack code={code:#x} reference={want} device={got}");
        }
    }
    println!("fp4_unpack codes=16 disagreements={fp4_disagreements}");
    held &= fp4_disagreements == 0;

    println!(
        "narrow_types verdict={}",
        if held {
            "the_reference_rounds_the_way_the_hardware_does"
        } else {
            "the_reference_and_the_hardware_round_differently"
        }
    );
    Ok(())
}
