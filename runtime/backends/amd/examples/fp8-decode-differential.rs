// =============================================================================
// File: fp8-decode-differential.rs
// Description: Every code an eight-bit float names, read back off the card by v_cvt_pk_f32_fp8 in both op_sel positions, against tenta-state's reference — exhaustive, bit for bit.
// Example: cargo run --release -p tenta-backend-amd --features amd --example fp8-decode-differential
// =============================================================================

//! **The direction the encode probe does not cover.**
//!
//! `narrow-convert-differential` proved `v_cvt_pk_fp8_f32` — a single-precision value narrowed to a
//! code — and found a rounding disagreement that turned out to be the reference's. It takes no
//! `op_sel`, and a reader cannot do without one: `v_cvt_pk_f32_fp8` converts one sixteen-bit half of
//! its source and there are two in a register.
//!
//! **What would go wrong is not a wrong number.** A kernel with the two halves the wrong way round
//! still converts every byte and still produces a value for every element — the elements are simply
//! in the wrong places. That is a defect no tolerance finds, no unit test reaches, and an attention
//! output would absorb into a plausible-looking row. So the order is proved before the instruction
//! enters a kernel, which is the same reason `int4-dot-differential` exists.
//!
//! Criterion, written before the run: **every one of the two hundred and fifty-six codes comes back
//! bit for bit what `tenta_state::encoding::codec::e4m3_to_f32` says it is**, in the position it was
//! given. Zero tolerance, and exhaustive rather than swept — the whole format fits in a run.

use std::io;

use tenta_backend_amd::kernels::wmma::NativeFp8DecodeProbeRunner;
use tenta_state::encoding::codec::e4m3_to_f32;

fn main() -> io::Result<()> {
    let codes: Vec<u8> = (0..NativeFp8DecodeProbeRunner::CODES)
        .map(|code| code as u8)
        .collect();
    let mut runner = NativeFp8DecodeProbeRunner::new()?;
    let answered = runner.run(&codes)?;

    let mut disagreements = 0usize;
    let mut not_a_number = 0usize;
    let mut first = None;
    for (code, device) in answered.iter().copied().enumerate() {
        // The reference answers `None` where a code names no number, which for `e4m3` is the two
        // that stand for a quiet NaN. The card answers a NaN there and both are right; a run counts
        // them rather than calling either a disagreement.
        let Some(wanted) = e4m3_to_f32(code as u8) else {
            not_a_number += usize::from(!device.is_nan());
            continue;
        };
        if device.to_bits() != wanted.to_bits() {
            disagreements += 1;
            first.get_or_insert((code, wanted, device));
        }
    }
    if let Some((code, wanted, device)) = first {
        println!(
            "fp8_decode first_disagreement code={code:#04x} reference={wanted} device={device}"
        );
    }
    println!(
        "fp8_decode codes={} disagreements={disagreements} \
         codes_that_name_no_number_answered_as_a_number={not_a_number} criterion=zero",
        answered.len()
    );
    println!(
        "fp8_decode verdict={}",
        if disagreements == 0 && not_a_number == 0 {
            "the_card_reads_every_code_where_the_reference_puts_it"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}
