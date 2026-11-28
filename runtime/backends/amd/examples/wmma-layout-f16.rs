// =============================================================================
// File: wmma-layout-f16.rs
// Description: Confirms on hardware that the gfx1201 half-precision matrix layout matches the integer one element for element, by running a full random product under the assumed layout.
// Example: cargo run -p tenta-backend-amd --features amd --example wmma-layout-f16
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::wmma::{NativeWmmaProbeF16Runner, WMMA_TILE};

/// Under the integer layout, lane `l` of an operand holds index `l % 16` of the free dimension
/// and the eight contraction values starting at `8 * (l / 16)`; the accumulator holds free index
/// `l % 16` and the eight rows starting at `8 * (l / 16)`.
fn lane_element(free: usize, contraction: usize) -> usize {
    let lane = contraction / 8 * 16 + free;
    lane * 8 + contraction % 8
}

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 31) as f32 - 15.0) / 4.0
}

fn main() -> io::Result<()> {
    let mut left_values = vec![0.0f32; WMMA_TILE * WMMA_TILE];
    let mut right_values = vec![0.0f32; WMMA_TILE * WMMA_TILE];
    let mut left = vec![0u16; WMMA_TILE * WMMA_TILE];
    let mut right = vec![0u16; WMMA_TILE * WMMA_TILE];
    for free in 0..WMMA_TILE {
        for contraction in 0..WMMA_TILE {
            let a = pseudo_random(0x1357_9bdf, free * WMMA_TILE + contraction);
            let b = pseudo_random(0x2468_ace0, free * WMMA_TILE + contraction);
            left_values[free * WMMA_TILE + contraction] = a;
            right_values[free * WMMA_TILE + contraction] = b;
            left[lane_element(free, contraction)] = half_bits(a);
            right[lane_element(free, contraction)] = half_bits(b);
        }
    }

    let mut runner = NativeWmmaProbeF16Runner::new()?;
    let observed = runner.run(&left, &right)?;

    let mut maximum = 0.0f32;
    for row in 0..WMMA_TILE {
        for column in 0..WMMA_TILE {
            let mut expected = 0.0f32;
            for contraction in 0..WMMA_TILE {
                expected += left_values[row * WMMA_TILE + contraction]
                    * right_values[column * WMMA_TILE + contraction];
            }
            let lane = row / 8 * 16 + column;
            let slot = lane * 8 + row % 8;
            maximum = maximum.max((observed[slot] - expected).abs());
        }
    }
    println!("wmma_f16_layout instruction=v_wmma_f32_16x16x16_f16 max_absolute_error={maximum}");
    // Negated method rather than the opposite operator: a difference that is not a number has to fail this, and every comparison with one answers false.
    if !maximum.lt(&1.0e-3) {
        return Err(io::Error::other(
            "half-precision matrix layout does not match the integer layout",
        ));
    }
    Ok(())
}

/// Exact conversion for the small half-integer values this probe uses.
fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if value == 0.0 {
        return sign;
    }
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = ((bits >> 13) & 0x3ff) as u16;
    sign | ((exponent as u16) << 10) | mantissa
}
