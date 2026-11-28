// =============================================================================
// File: wmma-layout-fp8.rs
// Description: Derives the exact gfx1201 eight-bit float WMMA operand and accumulator layout on hardware by one-hot probes, and verifies the whole derivation against a full random matrix product.
// Example: cargo run --release -p tenta-backend-amd --features amd --example wmma-layout-fp8
// =============================================================================

//! **Why neither integer probe answers for this one.**
//!
//! `wmma-layout.rs` established the `iu8` layout and `wmma-layout-iu4.rs` the `iu4` one.
//! `v_wmma_f32_16x16x16_fp8_fp8` is a third instruction: **two-register** operands rather than four,
//! depth sixteen rather than the four-bit product's thirty-two, and a single-precision accumulator
//! rather than an integer one. A kernel written against a guess would still compute a product — of
//! the wrong pairs, which is a defect no tolerance finds.
//!
//! **Why it matters now.** `what-to-read-fp8-values-with.md` prices the prompt attention over a narrow
//! value cache, and its cheap shape turns on one number: a transposing load moves **sixteen-bit
//! units**, so it moves eight-bit values in pairs, and the split that follows it is one `v_perm_b32`
//! a register only if the two halves of a unit belong to two positions of the same column. Whether
//! they do is exactly what this establishes.
//!
//! The method is the two integer probes' method. A one-hot against an all-ones operand names a row
//! or a column; two one-hots that multiply to something nonzero share a depth. Every value is a
//! small integer, which `e4m3` holds exactly and whose products and sums are exact in single
//! precision — so a disagreement here is a layout and never a rounding.

use std::io;

use tenta_backend_amd::kernels::wmma::NativeWmmaProbeFp8Runner;
use tenta_state::encoding::codec::e4m3_from_f32;

const LANES: usize = NativeWmmaProbeFp8Runner::LANES;
const PER_LANE: usize = NativeWmmaProbeFp8Runner::CODES_PER_LANE;
const POSITIONS: usize = NativeWmmaProbeFp8Runner::OPERAND_CODES;
const REGISTERS: usize = NativeWmmaProbeFp8Runner::REGISTERS;
const DEPTH: usize = NativeWmmaProbeFp8Runner::DEPTH;
const TILE: usize = 16;

fn codes(values: &[f32]) -> Vec<u8> {
    values.iter().copied().map(e4m3_from_f32).collect()
}

fn one_hot(position: usize) -> Vec<u8> {
    let mut values = vec![0.0f32; POSITIONS];
    values[position] = 1.0;
    codes(&values)
}

/// Accumulator slots holding a nonzero value, as `lane * 8 + register`.
fn nonzero(values: &[f32]) -> Vec<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| **value != 0.0)
        .map(|(index, _)| index)
        .collect()
}

/// Groups every operand position by the signature its one-hot leaves, and answers the group each
/// position belongs to together with how many groups there are.
fn group(signatures: &[Vec<usize>]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut of = vec![usize::MAX; signatures.len()];
    for (position, signature) in signatures.iter().enumerate() {
        if signature.is_empty() {
            continue;
        }
        let index = groups
            .iter()
            .position(|known| known == signature)
            .unwrap_or_else(|| {
                groups.push(signature.clone());
                groups.len() - 1
            });
        of[position] = index;
    }
    (of, groups)
}

/// A small integer in `-7..=7`, which `e4m3` holds exactly.
fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 15) as i64 - 7) as f32
}

fn main() -> io::Result<()> {
    let mut runner = NativeWmmaProbeFp8Runner::new()?;
    let ones = codes(&vec![1.0f32; POSITIONS]);
    println!(
        "wmma_instruction=v_wmma_f32_16x16x16_fp8_fp8 wave={LANES} tile={TILE} depth={DEPTH} \
         format=e4m3_both"
    );

    // **A code carries its own sign and this says so before anything else.** One entry of minus one
    // against an all-ones operand has to leave minus one somewhere.
    let mut minus = vec![0.0f32; POSITIONS];
    minus[0] = -1.0;
    let signed = runner.run(&codes(&minus), &ones)?;
    let negatives = signed.iter().filter(|value| **value == -1.0).count();
    println!("signedness negatives={negatives} expected=at_least_one");

    // A one-hot against an all-ones operand names one row of the result, and the other way round one
    // column.
    let mut row_signature = Vec::with_capacity(POSITIONS);
    let mut column_signature = Vec::with_capacity(POSITIONS);
    for position in 0..POSITIONS {
        row_signature.push(nonzero(&runner.run(&one_hot(position), &ones)?));
        column_signature.push(nonzero(&runner.run(&ones, &one_hot(position))?));
    }
    let (left_row, row_groups) = group(&row_signature);
    let (right_column, column_groups) = group(&column_signature);
    println!(
        "distinct_rows={} distinct_columns={} expected={TILE}",
        row_groups.len(),
        column_groups.len()
    );

    // Intersecting a row signature with a column signature names one accumulator slot.
    let mut result_row = vec![usize::MAX; LANES * REGISTERS];
    let mut result_column = vec![usize::MAX; LANES * REGISTERS];
    for (row, signature) in row_groups.iter().enumerate() {
        for slot in signature {
            result_row[*slot] = row;
        }
    }
    for (column, signature) in column_groups.iter().enumerate() {
        for slot in signature {
            result_column[*slot] = column;
        }
    }

    // **Depth is read pair by pair, for every position, and nothing is extended by a rule.** The
    // sixteen depths are named first by pairing row zero against column zero; then every remaining
    // position is tried against one representative of each named depth.
    let mut left_depth = vec![usize::MAX; POSITIONS];
    let mut right_depth = vec![usize::MAX; POSITIONS];
    let column_zero: Vec<usize> = (0..POSITIONS).filter(|p| right_column[*p] == 0).collect();
    let mut named = 0usize;
    for left_position in (0..POSITIONS).filter(|p| left_row[*p] == 0) {
        for right_position in &column_zero {
            if right_depth[*right_position] != usize::MAX {
                continue;
            }
            let product = runner.run(&one_hot(left_position), &one_hot(*right_position))?;
            if product.iter().any(|value| *value != 0.0) {
                left_depth[left_position] = named;
                right_depth[*right_position] = named;
                named += 1;
                break;
            }
        }
    }
    println!("depths_named={named} expected={DEPTH}");

    let mut left_of_depth = vec![usize::MAX; DEPTH.max(named)];
    let mut right_of_depth = vec![usize::MAX; DEPTH.max(named)];
    for position in 0..POSITIONS {
        if left_depth[position] != usize::MAX {
            left_of_depth[left_depth[position]] = position;
        }
        if right_depth[position] != usize::MAX {
            right_of_depth[right_depth[position]] = position;
        }
    }
    let mut dispatches = 0usize;
    for position in 0..POSITIONS {
        if left_depth[position] == usize::MAX {
            for (depth, representative) in right_of_depth.iter().enumerate() {
                if *representative == usize::MAX {
                    continue;
                }
                dispatches += 1;
                let product = runner.run(&one_hot(position), &one_hot(*representative))?;
                if product.iter().any(|value| *value != 0.0) {
                    left_depth[position] = depth;
                    break;
                }
            }
        }
        if right_depth[position] == usize::MAX {
            for (depth, representative) in left_of_depth.iter().enumerate() {
                if *representative == usize::MAX {
                    continue;
                }
                dispatches += 1;
                let product = runner.run(&one_hot(*representative), &one_hot(position))?;
                if product.iter().any(|value| *value != 0.0) {
                    right_depth[position] = depth;
                    break;
                }
            }
        }
    }
    println!("pairing_dispatches={dispatches}");

    println!("left_operand lane.byte -> row.k");
    for lane in [0usize, 1, 15, 16, 17, 31] {
        let cells: Vec<String> = (0..PER_LANE)
            .map(|byte| {
                let position = lane * PER_LANE + byte;
                format!("{}.{}", left_row[position], left_depth[position])
            })
            .collect();
        println!("  lane{lane:<3} {}", cells.join(" "));
    }
    println!("right_operand lane.byte -> k.col");
    for lane in [0usize, 1, 15, 16, 17, 31] {
        let cells: Vec<String> = (0..PER_LANE)
            .map(|byte| {
                let position = lane * PER_LANE + byte;
                format!("{}.{}", right_depth[position], right_column[position])
            })
            .collect();
        println!("  lane{lane:<3} {}", cells.join(" "));
    }
    println!("accumulator lane.register -> row.col");
    for lane in [0usize, 1, 15, 16, 17, 31] {
        let cells: Vec<String> = (0..REGISTERS)
            .map(|register| {
                let slot = lane * REGISTERS + register;
                format!("{}.{}", result_row[slot], result_column[slot])
            })
            .collect();
        println!("  lane{lane:<3} {}", cells.join(" "));
    }

    // **The one question the prompt attention asks of this layout.** A transposing load moves
    // sixteen-bit units, so the two bytes of a unit arrive together; the cheap shape needs them to
    // be two **depth positions of one column**, which is what makes the split one `v_perm_b32` a
    // register. Read off the derivation rather than assumed.
    let adjacent_bytes_are_depth = (0..POSITIONS)
        .step_by(2)
        .filter(|position| {
            let (a, b) = (*position, position + 1);
            right_column[a] != usize::MAX
                && right_column[a] == right_column[b]
                && right_depth[a] != right_depth[b]
        })
        .count();
    println!(
        "unit_pairs_that_are_two_depths_of_one_column={adjacent_bytes_are_depth} of {}",
        POSITIONS / 2
    );

    // **The derivation is a claim; a full random product is the test of it.**
    let left_lane: Vec<f32> = (0..POSITIONS)
        .map(|index| pseudo_random(0x51ED_2701, index))
        .collect();
    let right_lane: Vec<f32> = (0..POSITIONS)
        .map(|index| pseudo_random(0x9E37_79B9, index))
        .collect();
    let mut left = [[0.0f32; DEPTH]; TILE];
    let mut right = [[0.0f32; TILE]; DEPTH];
    let mut unplaced = 0usize;
    for position in 0..POSITIONS {
        if left_row[position] == usize::MAX || left_depth[position] == usize::MAX {
            unplaced += 1;
        } else {
            left[left_row[position]][left_depth[position]] = left_lane[position];
        }
        if right_column[position] == usize::MAX || right_depth[position] == usize::MAX {
            unplaced += 1;
        } else {
            right[right_depth[position]][right_column[position]] = right_lane[position];
        }
    }
    let mut expected = [[0.0f32; TILE]; TILE];
    for (row, expected_row) in expected.iter_mut().enumerate() {
        for (column, cell) in expected_row.iter_mut().enumerate() {
            *cell = (0..DEPTH).map(|k| left[row][k] * right[k][column]).sum();
        }
    }
    let observed = runner.run(&codes(&left_lane), &codes(&right_lane))?;
    let mismatches = (0..LANES * REGISTERS)
        .filter(|slot| {
            let row = result_row[*slot];
            let column = result_column[*slot];
            row == usize::MAX || column == usize::MAX || observed[*slot] != expected[row][column]
        })
        .count();
    println!("unplaced_positions={unplaced} full_product_mismatches={mismatches}");
    println!(
        "wmma_fp8_layout={}",
        if unplaced == 0 && mismatches == 0 && negatives > 0 {
            "verified"
        } else {
            "not_established"
        }
    );
    if unplaced != 0 || mismatches != 0 {
        return Err(io::Error::other(
            "the derived eight-bit float WMMA layout failed its own verification",
        ));
    }
    Ok(())
}
