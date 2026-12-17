// =============================================================================
// File: tables.rs
// Description: VoxCPM2's host-computed tables every backend reads as given (ADR-0071): the rotation's cos and sin of a position, as upstream's MiniCPMLongRoPE computes them in f32, the flow's time sinusoid, the VAE's weight norm folded and its transposed convolutions laid out as one product.
// Example: let (cos, sin) = tenta_tts::voxcpm2::tables::rope_angles(7, 10_000.0, &factors);
// =============================================================================

//! A backend reads these values, it does not compute them: the oracle and every device then rotate by the same
//! angles and condition the flow on the same time row, so what differs between them is the arithmetic of their
//! products alone.

/// **The rotation's table for one position**: `cos` and `sin` of `position / factor[i] · theta^(-2i/d)`, `i < d/2`,
/// `d` twice the factors' count.
#[must_use]
pub fn rope_angles(position: usize, theta: f32, factors: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let dim = (factors.len() * 2) as f32;
    let mut cos = Vec::with_capacity(factors.len());
    let mut sin = Vec::with_capacity(factors.len());
    for (index, factor) in factors.iter().enumerate() {
        let inverse = 1.0 / theta.powf((2 * index) as f32 / dim);
        let angle = (position as f32 * (1.0 / factor)) * inverse;
        cos.push(angle.cos());
        sin.push(angle.sin());
    }
    (cos, sin)
}

/// **The rotation's table for `positions` positions**, position-major: `cos` of each pair, then its `sin`, `factors`
/// values each (`positions × 2 × factors` floats), as a device reads it.
#[must_use]
pub fn rope_table(positions: usize, theta: f32, factors: &[f32]) -> Vec<f32> {
    let mut table = Vec::with_capacity(positions * 2 * factors.len());
    for position in 0..positions {
        let (cos, sin) = rope_angles(position, theta, factors);
        table.extend(cos);
        table.extend(sin);
    }
    table
}

/// **`SinusoidalPosEmb(width)(t)`** with upstream's scale of 1000: `[sin(1000 t eᵢ)…, cos(1000 t eᵢ)…]`, `eᵢ =
/// exp(-i ln(10⁴) / (half - 1))`.
#[must_use]
pub fn time_sinusoid(t: f32, width: usize) -> Vec<f32> {
    let half = width / 2;
    let step = (10_000f32).ln() / (half as f32 - 1.0);
    let args: Vec<f32> = (0..half)
        .map(|i| 1000.0 * t * (i as f32 * -step).exp())
        .collect();
    args.iter()
        .map(|a| a.sin())
        .chain(args.iter().map(|a| a.cos()))
        .collect()
}

/// **Weight norm folded**: `v` becomes `g · v / ‖v‖`, a slice of `slice` values a gain (PyTorch's `weight_norm` over
/// its first axis: a convolution's output channel, a transposed convolution's input channel), the norm summed in `f64`.
pub fn fold_weight_norm(gain: &[f32], direction: &mut [f32], slice: usize) {
    for (g, values) in gain.iter().zip(direction.chunks_exact_mut(slice.max(1))) {
        let norm = values
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            .sqrt() as f32;
        let factor = *g / norm;
        for value in values {
            *value *= factor;
        }
    }
}

/// **A decoder block's transposed convolution as one product** over the row `[y[t], y[t - 1]]` (`2 inputs` wide):
/// `weight` is PyTorch's `inputs × outputs × 2 stride`; row `phase · outputs + o` of the answer (`stride · outputs`
/// rows) is tap `phase` of output `o` against `y[t]`, then tap `phase + stride` against `y[t - 1]`, so the product's
/// row `t` is output frames `t · stride` to `t · stride + stride - 1`, frame-major.
#[must_use]
pub fn up_phase_matrix(weight: &[f32], inputs: usize, outputs: usize, stride: usize) -> Vec<f32> {
    let kernel = 2 * stride;
    let mut matrix = vec![0.0f32; stride * outputs * 2 * inputs];
    for (row, values) in matrix.chunks_exact_mut((2 * inputs).max(1)).enumerate() {
        let (phase, o) = (row / outputs.max(1), row % outputs.max(1));
        let (near, far) = values.split_at_mut(inputs);
        for (i, (a, b)) in near.iter_mut().zip(far.iter_mut()).enumerate() {
            let at = (i * outputs + o) * kernel;
            *a = weight.get(at + phase).copied().unwrap_or(0.0);
            *b = weight.get(at + phase + stride).copied().unwrap_or(0.0);
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::{fold_weight_norm, rope_angles, rope_table, time_sinusoid, up_phase_matrix};

    #[test]
    fn position_zero_turns_nothing_and_the_table_is_position_major() {
        let factors = [1.0_f32, 2.0, 4.0];
        let (cos, sin) = rope_angles(0, 10_000.0, &factors);
        assert_eq!(cos, vec![1.0; 3]);
        assert_eq!(sin, vec![0.0; 3]);
        let table = rope_table(3, 10_000.0, &factors);
        let (cos2, sin2) = rope_angles(2, 10_000.0, &factors);
        assert_eq!(&table[12..15], &cos2[..]);
        assert_eq!(&table[15..18], &sin2[..]);
    }

    #[test]
    fn time_zero_is_zero_sines_then_unit_cosines() {
        let row = time_sinusoid(0.0, 8);
        assert_eq!(row, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn a_fold_scales_each_slice_to_its_gain() {
        let mut v = vec![3.0, 4.0, 0.0, 2.0];
        fold_weight_norm(&[10.0, 1.0], &mut v, 2);
        assert_eq!(v, vec![6.0, 8.0, 0.0, 1.0]);
    }

    #[test]
    fn the_phase_matrix_pairs_each_tap_with_the_frame_it_reads() {
        // two inputs, one output, stride 2: weight[i][0][tap] = 10 i + tap
        let weight = [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0];
        let matrix = up_phase_matrix(&weight, 2, 1, 2);
        assert_eq!(matrix, vec![0.0, 10.0, 2.0, 12.0, 1.0, 11.0, 3.0, 13.0]);
    }
}
