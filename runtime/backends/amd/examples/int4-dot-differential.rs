// =============================================================================
// File: int4-dot-differential.rs
// Description: The INT4 key dot product this board will run in the resident cache reader, against an exact integer reference — bit for bit, because both sides sum integers and apply the two scales once.
// Example: cargo run --release -p tenta-backend-amd --features amd --example int4-dot-differential
// =============================================================================

use std::io;

use tenta_backend_amd::kernels::gemm::half_value;
use tenta_backend_amd::kernels::wmma::NativeInt4DotProbeRunner;
use tenta_state::encoding::codec::{decode_int4_row, encode_int4_row};

const ELEMENTS: usize = NativeInt4DotProbeRunner::ELEMENTS;
const PER_LANE: usize = NativeInt4DotProbeRunner::PER_LANE;
const LANES: usize = NativeInt4DotProbeRunner::LANES;

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

/// The signed code a nibble stands for.
fn signed_nibble(nibble: u8) -> i32 {
    if nibble < 8 {
        i32::from(nibble)
    } else {
        i32::from(nibble) - 16
    }
}

/// **The query, laid out the way the widening produces the keys.** A dword of eight nibbles widens to
/// `x & 0x0f0f0f0f` holding elements `0,2,4,6` and `(x >> 4) & 0x0f0f0f0f` holding `1,3,5,7`, so the
/// query's bytes have to arrive in that order. In the reader this is one shuffle while the query is
/// already going through local memory.
fn interleave(codes: &[i8]) -> Vec<i8> {
    let mut out = Vec::with_capacity(codes.len());
    for lane in codes.as_chunks::<PER_LANE>().0 {
        for half in [0usize, 8] {
            for parity in [0usize, 1] {
                for step in 0..4 {
                    out.push(lane[half + step * 2 + parity]);
                }
            }
        }
    }
    out
}

fn main() -> io::Result<()> {
    let mut state = 0xd07_1201u32;
    // A key row whose blocks land on different scales, and a query of the same width.
    let keys: Vec<f32> = (0..ELEMENTS)
        .map(|index| stir(&mut state) * (1.0 + (index / 32 % 11) as f32))
        .collect();
    let raw_query: Vec<f32> = (0..ELEMENTS).map(|_| stir(&mut state)).collect();

    let packed = encode_int4_row(&keys).map_err(io::Error::other)?;
    let decoded = decode_int4_row(&packed, ELEMENTS).map_err(io::Error::other)?;

    // The query in eight bits under one scale. This is the probe's input, not a claim about the
    // device: what is under test is what the card does with these codes.
    let peak = raw_query.iter().fold(0.0f32, |held, v| held.max(v.abs()));
    let query_scale = peak / 127.0;
    let query: Vec<i8> = raw_query
        .iter()
        .map(|value| (value / query_scale).round().clamp(-127.0, 127.0) as i8)
        .collect();

    let mut runner = NativeInt4DotProbeRunner::new()?;
    let device = runner.run(&packed, &interleave(&query), query_scale)?;

    // **The reference sums integers and applies the two scales once, because that is what the card
    // does.** A float accumulation over sixteen products would differ in its last bits and there
    // would be nothing to conclude from the difference.
    let scales = ELEMENTS / 2;
    let mut disagreements = 0usize;
    let mut worst = 0.0f32;
    let mut tie_to_reference = 0usize;
    for (lane, answered) in device.iter().copied().enumerate() {
        let mut sum = 0i32;
        for step in 0..PER_LANE {
            let element = lane * PER_LANE + step;
            let byte = packed[element / 2];
            let nibble = if element.is_multiple_of(2) {
                byte & 0x0f
            } else {
                byte >> 4
            };
            // Tie the nibble reading to the reference rather than to this file's own arithmetic: the
            // value the reference decodes is the block's scale times this code.
            let code = signed_nibble(nibble);
            let block = element / 32;
            let scale = scale_at(&packed[scales + block * 2..]);
            if scale != 0.0 {
                let named = decoded[element] / scale;
                if (named - code as f32).abs() > 0.001 {
                    println!(
                        "int4_dot nibble_disagrees element={element} reference={named} read={code}"
                    );
                }
                tie_to_reference += 1;
            }
            sum += i32::from(query[element]) * code;
        }
        let block = lane / 2;
        let scale = scale_at(&packed[scales + block * 2..]);
        let want = sum as f32 * scale * query_scale;
        if answered.to_bits() != want.to_bits() {
            disagreements += 1;
            let gap = (answered - want).abs();
            if gap > worst {
                worst = gap;
            }
            if disagreements == 1 {
                println!(
                    "int4_dot first_disagreement lane={lane} reference={want} device={answered}"
                );
            }
        }
    }
    println!(
        "int4_dot lanes={LANES} elements={ELEMENTS} nibbles_tied_to_reference={tie_to_reference} \
         disagreements={disagreements} worst_gap={worst}"
    );
    println!(
        "int4_dot verdict={}",
        if disagreements == 0 {
            "the_card_answers_the_exact_integer_product"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}

/// A half-precision scale read out of the row's scale plane, through the decoder every other reader
/// of a half in this backend uses — including the one that refuses to turn a saturated exponent into
/// a finite number.
fn scale_at(plane: &[u8]) -> f32 {
    half_value(u16::from_le_bytes([plane[0], plane[1]]))
}
