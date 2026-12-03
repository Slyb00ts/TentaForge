// =============================================================================
// File: rotary.rs
// Description: The rotary's frequencies and angles every engine reads (ADR-0016 amendment of 2026-12-02, slice 5's shared move): the frequency of a pair in f64, an angle as the position times the frequency in f64 with tenta-cos and tenta-sin v1 each rounded once, Gemma 4's full-attention frequencies divided by the file's rope_freqs factors, and the three constants of Gemma 4's per-layer input.
// Example: let angles = rotary_angles(&half_frequencies(256, 10_000.0), position, &mut row);
// =============================================================================

//! **One definition for every engine.** The CPU oracle computes its rotary from these functions, and a GPU backend
//! reads the host's angle tables made by them (slice 5's definitions: the rotary from the host's angle tables), so a
//! row's angles are the same bits on every device.

/// **The rotary's frequencies** `base^(−2i / rotary)` for `i < rotary / 2`, in `f64`.
#[must_use]
pub fn half_frequencies(rotary: usize, base: f32) -> Vec<f64> {
    (0..rotary / 2)
        .map(|index| f64::from(base).powf(-2.0 * index as f64 / rotary as f64))
        .collect()
}

/// **The cosines (first half of `angles`) and sines (second half) of every frequency at `position`**: the angle in
/// `f64`, `tenta-cos` and `tenta-sin` v1 (from one reduction, `tenta_sin_cos`), each rounded once.
///
/// # Panics
///
/// `angles` shorter than two values a frequency: a caller's sizing fault, never a row's.
pub fn rotary_angles(frequencies: &[f64], position: usize, angles: &mut [f32]) {
    let half = frequencies.len();
    assert!(
        angles.len() >= 2 * half,
        "an angle row holds a cosine and a sine of every frequency"
    );
    let (cosines, sines) = angles.split_at_mut(half);
    for ((frequency, cosine), sine) in frequencies.iter().zip(cosines).zip(sines) {
        let (sin, cos) = tenta_numerics::tenta_sin_cos(position as f64 * frequency);
        *cosine = cos as f32;
        *sine = sin as f32;
    }
}

/// **Gemma 4's full-attention frequencies**: [`half_frequencies`] of the head at the full layers' base, each divided by
/// its `rope_freqs` factor in `f64` (llama.cpp's reading of the file: on E2B 64 of 256 pairs turn, the rest at an angle
/// of about `10^−30`).
#[must_use]
pub fn divided_frequencies(head: usize, base: f32, factors: &[f32]) -> Vec<f64> {
    half_frequencies(head, base)
        .into_iter()
        .zip(factors)
        .map(|(frequency, factor)| frequency / f64::from(*factor))
        .collect()
}

/// **The three constants of Gemma 4's per-layer input** `P[l] = (rms(W·h · projection)·w + T[tok][l] · table) · sum`:
/// `hidden^−½`, `√per_layer` and `2^−½`, each computed in `f64` and rounded once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerLayerScales {
    /// `hidden^−½`, the projection's scale before its norm.
    pub projection: f32,
    /// `√per_layer`, the token table's scale.
    pub table: f32,
    /// `2^−½`, the scale of the sum.
    pub sum: f32,
}

impl PerLayerScales {
    /// The constants of a model of `hidden` widths and `per_layer` values a layer.
    #[must_use]
    pub fn of(hidden: usize, per_layer: usize) -> Self {
        Self {
            projection: (1.0 / (hidden as f64).sqrt()) as f32,
            table: (per_layer as f64).sqrt() as f32,
            sum: std::f64::consts::FRAC_1_SQRT_2 as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_angles_are_their_f64_definition_and_the_scales_round_once() {
        let frequencies = half_frequencies(8, 10_000.0);
        assert_eq!(frequencies.len(), 4);
        assert_eq!(frequencies[0], 1.0);
        let mut angles = [0.0_f32; 8];
        rotary_angles(&frequencies, 7, &mut angles);
        for (pair, frequency) in frequencies.iter().enumerate() {
            let angle = 7.0 * frequency;
            assert_eq!(angles[pair], tenta_numerics::tenta_cos(angle) as f32);
            assert_eq!(angles[4 + pair], tenta_numerics::tenta_sin(angle) as f32);
        }
        let divided = divided_frequencies(8, 10_000.0, &[1.0, 2.0, 1e30, 4.0]);
        assert_eq!(divided[1], frequencies[1] / 2.0);
        assert_eq!(divided[2], frequencies[2] / 1e30_f32 as f64);
        let scales = PerLayerScales::of(1536, 256);
        assert_eq!(scales.table, 16.0);
        assert_eq!(scales.projection, (1.0 / 1536_f64.sqrt()) as f32);
        assert_eq!(scales.sum, std::f64::consts::FRAC_1_SQRT_2 as f32);
    }
}
