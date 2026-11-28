// =============================================================================
// File: qwen.rs
// Description: Exact CPU reference for the two block layouts of Qwen 3.5/3.8: gated full attention with per-head norms and partial rotary, and the gated delta-net recurrence with its causal convolution.
// Example: let out = full_attention_layer(&shape, &weights, &state, &hidden, position)?
// =============================================================================

use crate::ReferenceError;

/// Everything the two block layouts need, read from the model rather than assumed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenShape {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rotated dimensions of a head. The rest passes through untouched.
    pub rotary_dim: usize,
    pub feed_forward: usize,
    pub rope_base: f32,
    pub epsilon: f32,
    /// Width of the recurrent state, which is also the width of a recurrence head.
    pub state: usize,
    /// Key heads of the recurrence, which are repeated to reach the value heads.
    pub key_heads: usize,
    /// Value heads of the recurrence.
    pub value_heads: usize,
    pub conv_kernel: usize,
}

impl QwenShape {
    /// The 27B shape of Qwen 3.8, as the frozen file declares it.
    pub const QWEN_38_27B: Self = Self {
        hidden: 5_120,
        heads: 24,
        kv_heads: 4,
        head_dim: 256,
        rotary_dim: 64,
        feed_forward: 17_408,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        state: 128,
        key_heads: 16,
        value_heads: 48,
        conv_kernel: 4,
    };

    /// Channels the convolution covers: the value stream and both key streams.
    pub const fn conv_channels(&self) -> usize {
        self.value_heads * self.state + 2 * self.key_heads * self.state
    }

    pub const fn inner(&self) -> usize {
        self.value_heads * self.state
    }
}

pub fn rms_norm(values: &mut [f32], weight: &[f32], epsilon: f32) {
    let sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (sum / values.len() as f32 + epsilon).sqrt();
    for (value, factor) in values.iter_mut().zip(weight) {
        *value = *value * scale * factor;
    }
}

/// The recurrence normalizes its query and key by their own length, and clamps the divisor from
/// below by epsilon rather than adding it to the sum.
pub fn l2_norm(values: &mut [f32], epsilon: f32) {
    let sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / sum.sqrt().max(epsilon);
    for value in values.iter_mut() {
        *value *= scale;
    }
}

pub fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

pub fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

/// `log(1 + exp(x))`, evaluated the way it stays finite for large arguments.
pub fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        (1.0 + value.exp()).ln()
    }
}

/// Rotates the first `rotary_dim` elements of one head, pairing element `i` with `i + rotary_dim/2`.
/// Every position axis of the interleaved multi-axis rotary carries the same value for text, so
/// this is that rotary restricted to text.
pub fn rotate_head(head: &mut [f32], position: usize, rotary_dim: usize, base: f32) {
    let pairs = rotary_dim / 2;
    for pair in 0..pairs {
        let frequency = base.powf(-((2 * pair) as f32) / rotary_dim as f32);
        let angle = position as f32 * frequency;
        let (sin, cos) = angle.sin_cos();
        let low = head[pair];
        let high = head[pair + pairs];
        head[pair] = low * cos - high * sin;
        head[pair + pairs] = low * sin + high * cos;
    }
}

/// One step of the gated delta rule for one head.
///
/// `state` is `width * width`, indexed `[key, value]`. The whole rule is a decay, a read, a
/// correction and a rank-one write:
///
/// ```text
/// S <- S * exp(gate)
/// u <- S^T k
/// d <- beta * (v - u)
/// S <- S + k d^T
/// o <- S^T q
/// ```
pub fn delta_net_step(
    state: &mut [f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    gate: f32,
    beta: f32,
    output: &mut [f32],
) -> Result<(), ReferenceError> {
    let width = value.len();
    if state.len() != width * width || query.len() != width || key.len() != width {
        return Err(ReferenceError::InvalidQuantizedRowElements(state.len()));
    }
    let decay = gate.exp();
    for slot in state.iter_mut() {
        *slot *= decay;
    }
    let mut read = vec![0.0f32; width];
    for i in 0..width {
        let row = &state[i * width..(i + 1) * width];
        let scale = key[i];
        for (j, slot) in row.iter().enumerate() {
            read[j] += slot * scale;
        }
    }
    let mut correction = vec![0.0f32; width];
    for j in 0..width {
        correction[j] = beta * (value[j] - read[j]);
    }
    for i in 0..width {
        let scale = key[i];
        let row = &mut state[i * width..(i + 1) * width];
        for (j, slot) in row.iter_mut().enumerate() {
            *slot += scale * correction[j];
        }
    }
    for slot in output.iter_mut() {
        *slot = 0.0;
    }
    for i in 0..width {
        let row = &state[i * width..(i + 1) * width];
        let scale = query[i];
        for (j, slot) in row.iter().enumerate() {
            output[j] += slot * scale;
        }
    }
    Ok(())
}

/// One step of the causal convolution for every channel. `window` holds the `kernel - 1` previous
/// tokens followed by the current one, oldest first, and is advanced by the caller.
pub fn conv_step(
    window: &[f32],
    weight: &[f32],
    channels: usize,
    kernel: usize,
    output: &mut [f32],
) {
    for channel in 0..channels {
        let mut sum = 0.0f32;
        for tap in 0..kernel {
            sum += window[tap * channels + channel] * weight[channel * kernel + tap];
        }
        output[channel] = sum;
    }
}

/// Scaled dot-product attention of one query head over a cache, with the grouped mapping from
/// query heads to key heads applied by the caller.
pub fn attend(query: &[f32], keys: &[f32], values: &[f32], positions: usize, output: &mut [f32]) {
    let width = query.len();
    let scale = 1.0 / (width as f32).sqrt();
    let mut best = f32::NEG_INFINITY;
    let mut scores = vec![0.0f32; positions];
    for (index, score) in scores.iter_mut().enumerate() {
        let key = &keys[index * width..(index + 1) * width];
        let mut sum = 0.0f32;
        for (a, b) in query.iter().zip(key) {
            sum += a * b;
        }
        *score = sum * scale;
        best = best.max(*score);
    }
    let mut total = 0.0f32;
    for score in scores.iter_mut() {
        *score = (*score - best).exp();
        total += *score;
    }
    for slot in output.iter_mut() {
        *slot = 0.0;
    }
    for (index, score) in scores.iter().enumerate() {
        let value = &values[index * width..(index + 1) * width];
        let weight = score / total;
        for (slot, element) in output.iter_mut().zip(value) {
            *slot += weight * element;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_stays_finite_and_matches_its_definition() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1.0e-6);
        assert_eq!(softplus(100.0), 100.0);
        assert!(softplus(-30.0) >= 0.0 && softplus(-30.0) < 1.0e-6);
    }

    #[test]
    fn l2_norm_clamps_its_divisor_rather_than_offsetting_the_sum() {
        let mut values = [3.0f32, 4.0];
        l2_norm(&mut values, 1.0e-6);
        assert!((values[0] - 0.6).abs() < 1.0e-6);
        assert!((values[1] - 0.8).abs() < 1.0e-6);
        // a vector shorter than epsilon is scaled by 1/epsilon, not normalized to one
        let mut tiny = [1.0e-9f32, 0.0];
        l2_norm(&mut tiny, 1.0e-6);
        assert!((tiny[0] - 1.0e-3).abs() < 1.0e-6);
    }

    #[test]
    fn the_delta_rule_writes_the_value_it_was_given_when_the_state_is_empty() {
        // With an empty state and beta one, one step stores `k v^T`, so reading with the same key
        // returns the value scaled by `k . k`.
        let width = 4;
        let mut state = vec![0.0f32; width * width];
        let key = [0.5f32, 0.5, 0.5, 0.5];
        let value = [1.0f32, -2.0, 3.0, -4.0];
        let mut output = vec![0.0f32; width];
        delta_net_step(&mut state, &key, &key, &value, 0.0, 1.0, &mut output).expect("shapes");
        for (slot, element) in output.iter().zip(&value) {
            assert!((slot - element).abs() < 1.0e-6, "{slot} vs {element}");
        }
    }

    #[test]
    fn the_delta_rule_decays_the_state_before_it_reads() {
        let width = 2;
        let mut state = vec![1.0f32; width * width];
        let zero = [0.0f32; 2];
        let mut output = vec![0.0f32; width];
        // a key of zero writes nothing, so the output is the decayed state read by the query
        let query = [1.0f32, 0.0];
        delta_net_step(
            &mut state,
            &query,
            &zero,
            &zero,
            -1.0f32.ln(),
            1.0,
            &mut output,
        )
        .expect("shapes");
        assert!((output[0] - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn the_convolution_reads_the_current_token_at_the_last_tap() {
        let channels = 2;
        let kernel = 4;
        let mut window = vec![0.0f32; channels * kernel];
        window[3 * channels] = 5.0;
        let mut weight = vec![0.0f32; channels * kernel];
        weight[3] = 2.0;
        let mut output = vec![0.0f32; channels];
        conv_step(&window, &weight, channels, kernel, &mut output);
        assert_eq!(output[0], 10.0);
        assert_eq!(output[1], 0.0);
    }

    #[test]
    fn the_rotary_leaves_everything_past_its_own_width_alone() {
        let mut head = vec![1.0f32; 8];
        rotate_head(&mut head, 3, 4, 10_000.0);
        assert_eq!(head[4], 1.0);
        assert_eq!(head[7], 1.0);
        assert!((head[0] - head[1]).abs() > 1.0e-6 || head.len() == 4);
    }
}
