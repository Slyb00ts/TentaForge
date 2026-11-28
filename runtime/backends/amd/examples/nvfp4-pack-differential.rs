// =============================================================================
// File: nvfp4-pack-differential.rs
// Description: What this board packs a key and value row into, against `tenta-state`'s `nvfp4` reference, byte for byte over a corpus built to land on the boundaries a rounding rule is made of.
// Example: cargo run --release -p tenta-backend-amd --features amd --example nvfp4-pack-differential
// =============================================================================

use std::io;

use tenta_backend_amd::kernels::wmma::NativeKvPackNvfp4Runner;
use tenta_state::encoding::codec::{e4m3_to_f32, encode_nvfp4_row};

/// The magnitudes `e2m1` names.
const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// The midpoints between them: where the tie rule is the whole answer.
const MIDPOINTS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

const ELEMENTS: usize = NativeKvPackNvfp4Runner::ELEMENTS;
const BLOCK: usize = 16;
const ROWS: usize = 64;

/// A cheap deterministic spread. A cache holds values a model produced, not a pattern, and a packer
/// that only ever saw patterns would not have been shown a block whose peak sits in the middle.
fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 4.0
}

/// One block of the corpus. Its first element pins the block's scale to `scale`, because a scale is
/// chosen from the peak and a corpus that did not pin it would never land a value on a midpoint.
fn block(kind: usize, scale: f32, state: &mut u32) -> [f32; BLOCK] {
    let mut values = [0.0f32; BLOCK];
    if kind == 0 {
        // A block of nothing. It must pack to nothing, sign of zero included.
        return values;
    }
    values[0] = 6.0 * scale;
    for (index, slot) in values.iter_mut().enumerate().skip(1) {
        *slot = match kind {
            // Every code the format names, and its negative.
            1 => GRID[index % GRID.len()] * scale * if index % 3 == 0 { -1.0 } else { 1.0 },
            // Every tie, either sign.
            2 => {
                MIDPOINTS[index % MIDPOINTS.len()] * scale * if index % 2 == 0 { -1.0 } else { 1.0 }
            }
            // A hair below a tie and a hair above it: the two answers a tie sits between.
            3 => {
                let at = MIDPOINTS[index % MIDPOINTS.len()] * scale;
                f32::from_bits(at.to_bits() - 1)
            }
            4 => {
                let at = MIDPOINTS[index % MIDPOINTS.len()] * scale;
                f32::from_bits(at.to_bits() + 1)
            }
            // What a cache actually holds.
            5 => stir(state) * scale,
            // One extreme and fifteen values far under it, so the scale is chosen by a single
            // element and every other code lands on zero or the first step.
            6 => stir(state) * scale * 0.01,
            // Signed nothing under a scale that is not nothing: a code the decoder reads back as
            // minus zero, which is a bit the format spends and a packer can silently drop.
            _ => {
                if index % 2 == 0 {
                    -0.0
                } else {
                    0.0
                }
            }
        };
    }
    values
}

fn main() -> io::Result<()> {
    let mut keys = Vec::with_capacity(ROWS * ELEMENTS);
    let mut values = Vec::with_capacity(ROWS * ELEMENTS);
    let mut state = 0x5eed_1201u32;
    let mut blocks = 0usize;
    for row in 0..ROWS {
        for at in 0..ELEMENTS / BLOCK {
            // A scale from the `e4m3` ladder, so the corpus walks the exponents a real cache reaches
            // rather than sitting in one binade.
            let code = ((blocks * 7 + row) % 120 + 1) as u8;
            let scale = e4m3_to_f32(code)
                .filter(|value| *value > 0.0)
                .unwrap_or(1.0);
            keys.extend_from_slice(&block(at % 8, scale, &mut state));
            values.extend_from_slice(&block((at + 3) % 8, scale, &mut state));
            blocks += 1;
        }
    }

    let mut runner = NativeKvPackNvfp4Runner::new(ROWS)?;
    let (packed_keys, packed_values) = runner.run(&keys, &values)?;

    let mut disagreements = 0usize;
    let mut first = None;
    for (stream, (source, packed)) in [
        ("keys", (&keys, &packed_keys)),
        ("values", (&values, &packed_values)),
    ] {
        for row in 0..ROWS {
            let at = row * ELEMENTS;
            let want = encode_nvfp4_row(&source[at..at + ELEMENTS]).map_err(io::Error::other)?;
            let got = &packed[row * want.len()..(row + 1) * want.len()];
            for (byte, (reference, device)) in want.iter().zip(got.iter()).enumerate() {
                if reference != device {
                    disagreements += 1;
                    if first.is_none() {
                        // Which plane, and which block of it: a nibble byte holds two elements and a
                        // scale byte holds a whole block, so where the byte sits says what went wrong.
                        let plane = if byte < ELEMENTS / 2 {
                            "nibbles"
                        } else {
                            "scale"
                        };
                        let of = if byte < ELEMENTS / 2 {
                            byte / (BLOCK / 2)
                        } else {
                            byte - ELEMENTS / 2
                        };
                        first = Some(format!(
                            "nvfp4_pack first_disagreement stream={stream} row={row} plane={plane} \
                             block={of} reference={reference:#04x} device={device:#04x}"
                        ));
                    }
                }
            }
        }
    }
    if let Some(line) = &first {
        println!("{line}");
    }
    let bytes = 2 * ROWS * NativeKvPackNvfp4Runner::ROW_BYTES;
    println!(
        "nvfp4_pack rows={ROWS} blocks={} bytes={bytes} disagreements={disagreements}",
        2 * blocks
    );
    println!(
        "nvfp4_pack verdict={}",
        if disagreements == 0 {
            "the_card_packs_what_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}
