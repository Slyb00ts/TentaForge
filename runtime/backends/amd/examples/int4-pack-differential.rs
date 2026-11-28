// =============================================================================
// File: int4-pack-differential.rs
// Description: What this board packs a key row into in INT4 through the page table, against `tenta-state`'s reference, byte for byte over a corpus built to land on the boundaries a rounding rule is made of.
// Example: cargo run --release -p tenta-backend-amd --features amd --example int4-pack-differential
// =============================================================================

use std::io;

use tenta_backend_amd::kernels::wmma::NativeKvPackInt4Runner;
use tenta_state::encoding::codec::encode_int4_row;

const ELEMENTS: usize = NativeKvPackInt4Runner::ELEMENTS;
const BLOCK: usize = 32;
/// Three pages and a bit, so the table has a page that is not the first and a run that does not fill
/// its last page.
const ROWS: usize = 40;

/// A cheap deterministic spread. A cache holds values a model produced, not a pattern.
fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 4.0
}

/// One block of the corpus. Its first element pins the block's scale, because a scale is chosen from
/// the peak and a corpus that did not pin it would never place a value on a midpoint.
fn block(kind: usize, scale: f32, state: &mut u32) -> [f32; BLOCK] {
    let mut values = [0.0f32; BLOCK];
    if kind == 0 {
        return values;
    }
    values[0] = 7.0 * scale;
    for (index, slot) in values.iter_mut().enumerate().skip(1) {
        let step = (index % 7) as f32;
        *slot = match kind {
            // Every code the grid names, and its negative.
            1 => (index % 8) as f32 * scale * if index % 3 == 0 { -1.0 } else { 1.0 },
            // Every tie, either sign.
            2 => (step + 0.5) * scale * if index % 2 == 0 { -1.0 } else { 1.0 },
            // A hair below a tie and a hair above it.
            3 => f32::from_bits(((step + 0.5) * scale).to_bits() - 1),
            4 => f32::from_bits(((step + 0.5) * scale).to_bits() + 1),
            // What a cache actually holds.
            5 => stir(state) * scale,
            // One extreme over values far under it, so the scale is one element's.
            6 => stir(state) * scale * 0.01,
            // Signed nothing under a scale that is not nothing. A uniform grid has one zero and both
            // signs of a value that rounds to it are that code — unlike `e2m1`, which spends a bit
            // on the sign of its zero.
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
    let mut state = 0x1201_5eedu32;
    let mut blocks = 0usize;
    for row in 0..ROWS {
        for at in 0..ELEMENTS / BLOCK {
            // A scale walking the exponents a real cache reaches rather than sitting in one binade.
            let scale = f32::from_bits(((110 + (blocks * 5 + row) % 40) as u32) << 23);
            keys.extend_from_slice(&block(at % 8, scale, &mut state));
            blocks += 1;
        }
    }

    let mut runner = NativeKvPackInt4Runner::new(ROWS)?;
    let written = runner.run(&keys)?;

    let mut disagreements = 0usize;
    let mut first = None;
    for row in 0..ROWS {
        let at = row * ELEMENTS;
        let want = encode_int4_row(&keys[at..at + ELEMENTS]).map_err(io::Error::other)?;
        // Where the page table sent this row. A row that landed where an identity table would have
        // put it, in a run whose table is reversed, is a row the kernel placed without reading it.
        let page = runner.page_of(row / NativeKvPackInt4Runner::PAGE_POSITIONS);
        let index = page * NativeKvPackInt4Runner::PAGE_POSITIONS
            + row % NativeKvPackInt4Runner::PAGE_POSITIONS;
        let base = index * NativeKvPackInt4Runner::ROW_BYTES;
        let got = &written[base..base + want.len()];
        for (byte, (reference, device)) in want.iter().zip(got.iter()).enumerate() {
            if reference != device {
                disagreements += 1;
                if first.is_none() {
                    let plane = if byte < ELEMENTS / 2 {
                        "nibbles"
                    } else {
                        "scale"
                    };
                    let of = if byte < ELEMENTS / 2 {
                        byte / (BLOCK / 2)
                    } else {
                        (byte - ELEMENTS / 2) / 2
                    };
                    first = Some(format!(
                        "int4_pack first_disagreement row={row} at_index={index} plane={plane} \
                         block={of} reference={reference:#04x} device={device:#04x}"
                    ));
                }
            }
        }
    }
    if let Some(line) = &first {
        println!("{line}");
    }
    println!(
        "int4_pack rows={ROWS} blocks={blocks} bytes={} pages={} disagreements={disagreements}",
        ROWS * NativeKvPackInt4Runner::ROW_BYTES,
        ROWS.div_ceil(NativeKvPackInt4Runner::PAGE_POSITIONS)
    );
    println!(
        "int4_pack verdict={}",
        if disagreements == 0 {
            "the_card_packs_what_the_reference_says_where_the_table_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}
