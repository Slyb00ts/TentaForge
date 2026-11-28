// =============================================================================
// File: int4-append-differential.rs
// Description: The batched cache append that writes four-bit keys, in both value formats, on the card, against tenta-state's reference — byte for byte, over a chunk that crosses pages and a block table that is not the identity.
// Example: cargo run --release -p tenta-backend-amd --features amd --example int4-append-differential
// =============================================================================

//! **The criterion, written before the run.**
//!
//! Every packed key row the card writes is **byte for byte** what
//! `tenta_state::encoding::codec::encode_int4_row` produces from the same values, and every value
//! row is byte for byte the conversion its own format names — `half_bits` where the cache holds
//! halves, `e4m3_from_f32` where it holds codes. Zero tolerance on all of it: a code is chosen by
//! comparing against midpoints under the block's own scale, and a narrowing is a rounding both
//! sides take the same way.
//!
//! **Both value formats, over the same chunk**, because the two programs differ in four
//! instructions and it is exactly those four that decide where an element lands.
//!
//! **What is new here and not in `int4-decode-differential`.** That kernel packs the one position a
//! decode step appends, with a lane holding four elements of a head; this packs a whole chunk, with
//! a lane holding **one** element and a block of thirty-two spanning a whole wave — so the peak a
//! scale is chosen by is a different reduction over different lanes. Two programs write this cache
//! and it is one cache only where both agree with the same number.
//!
//! The chunk is deliberately longer than a page and does not begin at one: sixty-four positions
//! from position seven, over a block table that sends the last page first.

use std::io;

use tenta_backend_amd::kernels::chunk::KV_ELEMENTS;
use tenta_backend_amd::kernels::gemm::half_bits;
use tenta_backend_amd::kernels::int4_attention::{CacheFormat, NativeInt4AppendRunner};
use tenta_state::encoding::codec::{e4m3_from_f32, encode_int4_row};

/// Positions the run appends, and where the chunk begins.
const TOKENS: usize = 64;
const FIRST: usize = 7;
/// The cache the runner holds, comfortably more than the chunk reaches.
const POSITIONS: usize = 128;

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

fn main() -> io::Result<()> {
    let mut state = 0x00a9_9ed4u32;
    // A chunk whose blocks land on different scales, so the run walks more than one exponent — and
    // one block of every row is left at zero, because a block whose scale is zero has to store zeros
    // and not the signs of its zeros.
    let keys: Vec<f32> = (0..TOKENS * KV_ELEMENTS)
        .map(|index| {
            let block = index % KV_ELEMENTS / 32;
            if block == 3 {
                0.0
            } else {
                stir(&mut state) * (1.0 + (block % 11) as f32) * (1u32 << (block % 19)) as f32
            }
        })
        .collect();
    let values: Vec<f32> = (0..TOKENS * KV_ELEMENTS)
        .map(|_| stir(&mut state))
        .collect();

    // **Both runners are built before either is dispatched**: a second context opened after the
    // first is dropped fails to allocate its ring.
    let mut runners = [
        NativeInt4AppendRunner::new(CacheFormat::Int4, POSITIONS)?,
        NativeInt4AppendRunner::new(CacheFormat::Int4Fp8, POSITIONS)?,
    ];
    let mut failures = 0usize;
    for runner in &mut runners {
        failures += compare(runner, &keys, &values)?;
    }
    println!(
        "int4_append verdict={}",
        if failures == 0 {
            "the_card_packs_a_chunk_as_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}

/// One format's chunk, packed and compared.
fn compare(runner: &mut NativeInt4AppendRunner, keys: &[f32], values: &[f32]) -> io::Result<usize> {
    let narrow_values = runner.format() == CacheFormat::Int4Fp8;
    let name = if narrow_values { "int4_fp8" } else { "int4" };
    let (packed, written) = runner.run(FIRST, keys, values)?;

    let mut key_disagreements = 0usize;
    let mut value_disagreements = 0usize;
    let mut first_key = None;
    let mut first_value = None;
    for token in 0..TOKENS {
        let position = FIRST + token;
        let row = &keys[token * KV_ELEMENTS..(token + 1) * KV_ELEMENTS];
        let wanted = encode_int4_row(row).map_err(io::Error::other)?;
        let at = runner.row_offset(position);
        let answered = &packed[at..at + NativeInt4AppendRunner::ROW_BYTES];
        for (byte, (left, right)) in wanted.iter().zip(answered).enumerate() {
            if left != right {
                key_disagreements += 1;
                first_key.get_or_insert((position, byte, *left, *right));
            }
        }
        let at = runner.value_offset(position);
        for (element, value) in values[token * KV_ELEMENTS..(token + 1) * KV_ELEMENTS]
            .iter()
            .enumerate()
        {
            let (wanted, answered) = if narrow_values {
                (
                    u32::from(e4m3_from_f32(*value)),
                    u32::from(written[at + element]),
                )
            } else {
                let pair = at + element * 2;
                (
                    u32::from(half_bits(*value)),
                    u32::from(u16::from_le_bytes([written[pair], written[pair + 1]])),
                )
            };
            if wanted != answered {
                value_disagreements += 1;
                first_value.get_or_insert((position, element, wanted, answered));
            }
        }
    }
    if let Some((position, byte, wanted, answered)) = first_key {
        println!(
            "int4_append {name} first_key_disagreement position={position} byte={byte} \
             reference={wanted:#04x} device={answered:#04x}"
        );
    }
    if let Some((position, element, wanted, answered)) = first_value {
        println!(
            "int4_append {name} first_value_disagreement position={position} element={element} \
             reference={wanted:#06x} device={answered:#06x}"
        );
    }
    // Nothing outside the chunk may have been touched: a paged append that computed a row instead of
    // reading one would land somewhere, and somewhere is usually a position nobody asked about.
    let mut strays = 0usize;
    for position in 0..POSITIONS {
        if (FIRST..FIRST + TOKENS).contains(&position) {
            continue;
        }
        let at = runner.row_offset(position);
        strays += packed[at..at + NativeInt4AppendRunner::ROW_BYTES]
            .iter()
            .filter(|byte| **byte != 0)
            .count();
    }
    println!(
        "int4_append {name} tokens={TOKENS} first={FIRST} rows_bytes={} \
         key_disagreements={key_disagreements} value_disagreements={value_disagreements} \
         untouched_rows_written={strays} criterion=zero",
        NativeInt4AppendRunner::ROW_BYTES
    );
    Ok(usize::from(
        key_disagreements != 0 || value_disagreements != 0 || strays != 0,
    ))
}
