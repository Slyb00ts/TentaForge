// =============================================================================
// File: wmma-layout.rs
// Description: Derives the exact gfx1201 INT8 WMMA operand and accumulator layout on hardware using one-hot probes, then verifies it against a full random matrix product.
// Example: cargo run -p tenta-backend-amd --features amd --example wmma-layout
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::wmma::{NativeWmmaProbeRunner, WMMA_TILE};

const LANES: usize = 32;
const BYTES_PER_LANE: usize = 8;
const REGISTERS: usize = 8;
const POSITIONS: usize = LANES * BYTES_PER_LANE;

fn one_hot(position: usize) -> Vec<i8> {
    let mut values = vec![0i8; POSITIONS];
    values[position] = 1;
    values
}

/// Result positions holding a nonzero value, as `lane * 8 + register`.
fn nonzero_positions(values: &[i32]) -> Vec<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| **value != 0)
        .map(|(index, _)| index)
        .collect()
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
    let mut runner = NativeWmmaProbeRunner::new()?;
    let ones = vec![1i8; POSITIONS];
    println!("wmma_instruction=v_wmma_i32_16x16x16_iu8 wave=32 tile={WMMA_TILE}");

    // A one-hot against an all-ones B lights up exactly one result row.
    let mut row_signature: Vec<Vec<usize>> = Vec::with_capacity(POSITIONS);
    for position in 0..POSITIONS {
        row_signature.push(nonzero_positions(&runner.run(&one_hot(position), &ones)?));
    }
    // B one-hot against an all-ones A lights up exactly one result column.
    let mut column_signature: Vec<Vec<usize>> = Vec::with_capacity(POSITIONS);
    for position in 0..POSITIONS {
        column_signature.push(nonzero_positions(&runner.run(&ones, &one_hot(position))?));
    }

    let mut row_groups: Vec<Vec<usize>> = Vec::new();
    let mut left_row = vec![usize::MAX; POSITIONS];
    for (position, signature) in row_signature.iter().enumerate() {
        let group = row_groups.iter().position(|known| known == signature);
        let group = group.unwrap_or_else(|| {
            row_groups.push(signature.clone());
            row_groups.len() - 1
        });
        left_row[position] = group;
    }
    let mut column_groups: Vec<Vec<usize>> = Vec::new();
    let mut right_column = vec![usize::MAX; POSITIONS];
    for (position, signature) in column_signature.iter().enumerate() {
        let group = column_groups.iter().position(|known| known == signature);
        let group = group.unwrap_or_else(|| {
            column_groups.push(signature.clone());
            column_groups.len() - 1
        });
        right_column[position] = group;
    }
    println!(
        "distinct_rows={} distinct_columns={}",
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

    // Two operand positions share a depth index when their one-hot product is nonzero.
    let first_row_positions: Vec<usize> = (0..POSITIONS).filter(|p| left_row[*p] == 0).collect();
    let first_column_positions: Vec<usize> =
        (0..POSITIONS).filter(|p| right_column[*p] == 0).collect();
    let mut left_depth = vec![usize::MAX; POSITIONS];
    let mut right_depth = vec![usize::MAX; POSITIONS];
    for (depth, left_position) in first_row_positions.iter().enumerate() {
        for right_position in &first_column_positions {
            let product = runner.run(&one_hot(*left_position), &one_hot(*right_position))?;
            if product.iter().any(|value| *value != 0) {
                left_depth[*left_position] = depth;
                right_depth[*right_position] = depth;
                break;
            }
        }
    }
    // Every operand position with the same lane offset pattern carries the same depth,
    // so the first row and column extend to the whole matrix by construction.
    for position in 0..POSITIONS {
        let reference = first_row_positions
            .iter()
            .find(|candidate| {
                (*candidate % BYTES_PER_LANE) == (position % BYTES_PER_LANE)
                    && (*candidate / BYTES_PER_LANE) / 16 == (position / BYTES_PER_LANE) / 16
            })
            .copied();
        if let Some(reference) = reference {
            left_depth[position] = left_depth[reference];
        }
        let reference = first_column_positions
            .iter()
            .find(|candidate| {
                (*candidate % BYTES_PER_LANE) == (position % BYTES_PER_LANE)
                    && (*candidate / BYTES_PER_LANE) / 16 == (position / BYTES_PER_LANE) / 16
            })
            .copied();
        if let Some(reference) = reference {
            right_depth[position] = right_depth[reference];
        }
    }

    println!("left_operand lane.byte -> row.k");
    for lane in [0usize, 1, 15, 16, 17, 31] {
        let cells: Vec<String> = (0..BYTES_PER_LANE)
            .map(|byte| {
                let position = lane * BYTES_PER_LANE + byte;
                format!("{}.{}", left_row[position], left_depth[position])
            })
            .collect();
        println!("  lane{lane:<3} {}", cells.join(" "));
    }
    println!("right_operand lane.byte -> k.col");
    for lane in [0usize, 1, 15, 16, 17, 31] {
        let cells: Vec<String> = (0..BYTES_PER_LANE)
            .map(|byte| {
                let position = lane * BYTES_PER_LANE + byte;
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

    // Verify the derived layout end to end on a full signed-magnitude random product.
    let left_lane: Vec<i8> = (0..POSITIONS)
        .map(|index| pseudo_random(0x51ED_2701, index).abs())
        .collect();
    let right_lane: Vec<i8> = (0..POSITIONS)
        .map(|index| pseudo_random(0x9E37_79B9, index).abs())
        .collect();
    let mut left = [[0i32; WMMA_TILE]; WMMA_TILE];
    let mut right = [[0i32; WMMA_TILE]; WMMA_TILE];
    for position in 0..POSITIONS {
        left[left_row[position]][left_depth[position]] = i32::from(left_lane[position]);
        right[right_depth[position]][right_column[position]] = i32::from(right_lane[position]);
    }
    let mut expected = [[0i32; WMMA_TILE]; WMMA_TILE];
    for (row, expected_row) in expected.iter_mut().enumerate() {
        for (column, cell) in expected_row.iter_mut().enumerate() {
            *cell = (0..WMMA_TILE)
                .map(|depth| left[row][depth] * right[depth][column])
                .sum();
        }
    }
    let observed = runner.run(&left_lane, &right_lane)?;
    let mut mismatches = 0usize;
    for slot in 0..LANES * REGISTERS {
        if observed[slot] != expected[result_row[slot]][result_column[slot]] {
            mismatches += 1;
        }
    }
    println!("full_product_mismatches={mismatches}");
    if mismatches != 0 {
        return Err(io::Error::other("derived WMMA layout failed verification"));
    }
    println!("wmma_layout=verified");
    Ok(())
}
