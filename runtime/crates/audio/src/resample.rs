// =============================================================================
// File: resample.rs
// Description: Down-mix to mono and a polyphase windowed-sinc resampler to 16 kHz (Kaiser window, 32 taps a side at the lower rate, cutoff 0.97 of the new Nyquist), computed in f64.
// Example: let mono16k = tenta_audio::resample::to_16k(&mono, 44_100)?;
// =============================================================================

use crate::{AudioError, SPEECH_SAMPLE_RATE};

/// Taps a side, counted at the lower of the two rates.
pub const TAPS_A_SIDE: usize = 32;
/// The Kaiser window's shape parameter.
pub const KAISER_BETA: f64 = 8.6;
/// The cutoff as a fraction of the new Nyquist.
pub const CUTOFF: f64 = 0.97;
/// The most phases (the reduced up-sampling factor) the table serves: every common rate is under 700.
const MAX_PHASES: u32 = 1_024;

/// **The mean of the channels, in `f32`**, one sample a frame.
#[must_use]
pub fn downmix(interleaved: &[f32], channels: u16) -> Vec<f32> {
    let channels = usize::from(channels.max(1));
    if channels == 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

/// The modified Bessel function of the first kind, order zero, by its power series.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut term, mut sum) = (1.0_f64, 1.0_f64);
    for k in 1..200 {
        term *= quarter / (f64::from(k) * f64::from(k));
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// **Resamples mono audio to 16 kHz.** Output sample `n` sits at input time `n * rate / 16000`; each
/// output is a Kaiser-windowed sinc sum whose weights are normalised to sum to one (a DC gain of
/// exactly one). The window spans `TAPS_A_SIDE` taps a side at the lower of the two rates, so a
/// down-sampling filter widens in input samples; the cutoff is [`CUTOFF`] of the lower Nyquist.
///
/// # Errors
///
/// [`AudioError::SampleRate`] for a rate whose reduced ratio to 16 kHz needs more than 1,024 phases.
pub fn to_16k(input: &[f32], rate: u32) -> Result<Vec<f32>, AudioError> {
    if rate == SPEECH_SAMPLE_RATE {
        return Ok(input.to_vec());
    }
    if rate == 0 {
        return Err(AudioError::SampleRate(rate));
    }
    let divisor = gcd(rate, SPEECH_SAMPLE_RATE);
    let (up, down) = (SPEECH_SAMPLE_RATE / divisor, rate / divisor);
    if up > MAX_PHASES {
        return Err(AudioError::SampleRate(rate));
    }
    // Everything below is in units of input samples. `scale` stretches the filter when the input is
    // the faster rate; `fc` is the cutoff in cycles per input sample.
    let scale = (f64::from(rate) / f64::from(SPEECH_SAMPLE_RATE)).max(1.0);
    let reach = TAPS_A_SIDE as f64 * scale;
    let fc = 0.5 * CUTOFF / scale;
    let half = reach.ceil() as i64;
    let width = (2 * half) as usize;
    let denominator = bessel_i0(KAISER_BETA);
    // One row of weights for each phase of the reduced ratio, indexed by `numerator % up`.
    let table: Vec<Vec<f64>> = (0..up)
        .map(|phase| {
            let offset = f64::from(phase) / f64::from(up);
            let mut row: Vec<f64> = (0..width)
                .map(|tap| {
                    let x = (tap as i64 - half + 1) as f64 - offset;
                    let u = x / reach;
                    if u.abs() >= 1.0 {
                        return 0.0;
                    }
                    let window = bessel_i0(KAISER_BETA * (1.0 - u * u).sqrt()) / denominator;
                    let arg = core::f64::consts::TAU * fc * x;
                    let sinc = if x == 0.0 {
                        2.0 * fc
                    } else {
                        tenta_numerics::tenta_sin(arg) / (core::f64::consts::PI * x)
                    };
                    sinc * window
                })
                .collect();
            let total: f64 = row.iter().sum();
            for weight in &mut row {
                *weight /= total;
            }
            row
        })
        .collect();
    let out_len = (input.len() as u64 * u64::from(up)).div_ceil(u64::from(down)) as usize;
    let mut output = Vec::with_capacity(out_len);
    for n in 0..out_len as u64 {
        let position = n * u64::from(down);
        let base = (position / u64::from(up)) as i64;
        let phase = (position % u64::from(up)) as usize;
        let row = table.get(phase).map_or(&[][..], Vec::as_slice);
        let first = base - half + 1;
        let mut sum = 0.0_f64;
        for (tap, weight) in row.iter().enumerate() {
            let index = first + tap as i64;
            if index >= 0
                && let Some(value) = input.get(index as usize)
            {
                sum += weight * f64::from(*value);
            }
        }
        output.push(sum as f32);
    }
    Ok(output)
}
