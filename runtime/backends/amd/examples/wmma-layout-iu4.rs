// =============================================================================
// File: wmma-layout-iu4.rs
// Description: Derives the exact gfx1201 four-bit WMMA operand and accumulator layout on hardware by one-hot probes, checks that a code above seven is read as a negative number, and verifies the whole derivation against a full random matrix product.
// Example: cargo run --release -p tenta-backend-amd --features amd --example wmma-layout-iu4
// =============================================================================

//! **Why this is not a reading of the eight-bit layout.**
//!
//! `wmma-layout.rs` established which lane and which byte of an `iu8` operand carry which element of
//! the matrix. `v_wmma_i32_16x16x32_iu4` is a different instruction, not that one with narrower
//! elements: its depth is **thirty-two** rather than sixteen, so a lane carries twice as many depth
//! positions in the same eight bytes. Where the second sixteen land is exactly what nobody here
//! knows, and a kernel written against a guess would still compute a product — of the wrong pairs.
//!
//! **Why it matters now.** `what-to-compute-prefill-keys-with.md` prices three shapes for the prompt
//! attention over a four-bit key cache, and the cheapest of them turns on one number: this
//! instruction's depth is thirty-two, which is exactly the block a scale covers, so one product is
//! one block and the scale lands where the accumulator ends. That shape cannot be written without
//! this layout.
//!
//! The method is the eight-bit probe's method. A one-hot against an all-ones operand names a row or
//! a column; two one-hots that multiply to something nonzero share a depth.

use std::io;
use tenta_backend_amd::kernels::wmma::NativeWmmaProbeIu4Runner;

const LANES: usize = NativeWmmaProbeIu4Runner::LANES;
const PER_LANE: usize = NativeWmmaProbeIu4Runner::NIBBLES_PER_LANE;
const POSITIONS: usize = NativeWmmaProbeIu4Runner::OPERAND_NIBBLES;
const REGISTERS: usize = NativeWmmaProbeIu4Runner::REGISTERS;
const DEPTH: usize = NativeWmmaProbeIu4Runner::DEPTH;
const TILE: usize = 16;

fn one_hot(position: usize) -> Vec<i8> {
    let mut values = vec![0i8; POSITIONS];
    values[position] = 1;
    values
}

/// Accumulator slots holding a nonzero value, as `lane * 8 + register`.
fn nonzero(values: &[i32]) -> Vec<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| **value != 0)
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

fn pseudo_random(seed: u64, index: usize) -> i8 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 15) as i64 - 7) as i8
}

fn main() -> io::Result<()> {
    let mut runner = NativeWmmaProbeIu4Runner::new()?;
    let ones = vec![1i8; POSITIONS];
    println!(
        "wmma_instruction=v_wmma_i32_16x16x32_iu4 wave={LANES} tile={TILE} depth={DEPTH} signed=both"
    );

    // **A code above seven is a negative number, and this says so before anything else.** One entry
    // of minus one against an all-ones operand has to leave minus one somewhere; if the operand were
    // read unsigned it would leave fifteen.
    let mut minus = vec![0i8; POSITIONS];
    minus[0] = -1;
    let signed = runner.run(&minus, &ones)?;
    let negatives = signed.iter().filter(|value| **value == -1).count();
    let fifteens = signed.iter().filter(|value| **value == 15).count();
    println!("signedness negatives={negatives} fifteens={fifteens} expected=negatives_only");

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

    // **Depth is read pair by pair, and for every position rather than for one row.** The
    // eight-bit probe derived depth for row zero and extended it by a rule about lane offsets; that
    // rule is exactly what is in question here — whether a lane's sixteen nibbles are sixteen depth
    // positions or half of thirty-two — so nothing is extended. Two one-hots whose product is
    // nonzero share a depth, and the search is bounded twice: first the thirty-two depths are named
    // by pairing row zero against column zero, then every remaining position is tried against one
    // representative of each named depth. Sixteen dispatches on average, and no rule.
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
            if product.iter().any(|value| *value != 0) {
                left_depth[left_position] = named;
                right_depth[*right_position] = named;
                named += 1;
                break;
            }
        }
    }
    println!("depths_named={named} expected={DEPTH}");

    // One representative of each depth on each side, which is what every other position is tried
    // against.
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
                if product.iter().any(|value| *value != 0) {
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
                if product.iter().any(|value| *value != 0) {
                    right_depth[position] = depth;
                    break;
                }
            }
        }
    }
    println!("pairing_dispatches={dispatches}");

    println!("left_operand lane.nibble -> row.k");
    for lane in [0usize, 1, 15, 16, 17, 31] {
        let cells: Vec<String> = (0..PER_LANE)
            .map(|nibble| {
                let position = lane * PER_LANE + nibble;
                format!("{}.{}", left_row[position], left_depth[position])
            })
            .collect();
        println!("  lane{lane:<3} {}", cells.join(" "));
    }
    println!("right_operand lane.nibble -> k.col");
    for lane in [0usize, 1, 15, 16, 17, 31] {
        let cells: Vec<String> = (0..PER_LANE)
            .map(|nibble| {
                let position = lane * PER_LANE + nibble;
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

    // **The derivation is a claim; a full random product is the test of it.** Codes are kept in
    // `-7..7` so the reference multiplies plain integers, and every position of both operands is
    // filled — so a position whose row, column or depth was derived wrongly moves the answer.
    let left_lane: Vec<i8> = (0..POSITIONS)
        .map(|index| pseudo_random(0x51ED_2701, index))
        .collect();
    let right_lane: Vec<i8> = (0..POSITIONS)
        .map(|index| pseudo_random(0x9E37_79B9, index))
        .collect();
    let mut left = [[0i32; DEPTH]; TILE];
    let mut right = [[0i32; TILE]; DEPTH];
    let mut unplaced = 0usize;
    for position in 0..POSITIONS {
        if left_row[position] == usize::MAX || left_depth[position] == usize::MAX {
            unplaced += 1;
        } else {
            left[left_row[position]][left_depth[position]] = i32::from(left_lane[position]);
        }
        if right_column[position] == usize::MAX || right_depth[position] == usize::MAX {
            unplaced += 1;
        } else {
            right[right_depth[position]][right_column[position]] = i32::from(right_lane[position]);
        }
    }
    let mut expected = [[0i32; TILE]; TILE];
    for (row, expected_row) in expected.iter_mut().enumerate() {
        for (column, cell) in expected_row.iter_mut().enumerate() {
            *cell = (0..DEPTH).map(|k| left[row][k] * right[k][column]).sum();
        }
    }
    let observed = runner.run(&left_lane, &right_lane)?;
    let mismatches = (0..LANES * REGISTERS)
        .filter(|slot| {
            let row = result_row[*slot];
            let column = result_column[*slot];
            row == usize::MAX || column == usize::MAX || observed[*slot] != expected[row][column]
        })
        .count();
    println!("unplaced_positions={unplaced} full_product_mismatches={mismatches}");
    println!(
        "wmma_iu4_layout={}",
        if unplaced == 0 && mismatches == 0 && negatives > 0 && fifteens == 0 {
            "verified"
        } else {
            "not_established"
        }
    );
    if unplaced != 0 || mismatches != 0 {
        return Err(io::Error::other(
            "the derived four-bit WMMA layout failed its own verification",
        ));
    }
    Ok(())
}
