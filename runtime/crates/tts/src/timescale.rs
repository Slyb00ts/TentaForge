// =============================================================================
// File: timescale.rs
// Description: A waveform spoken faster without a change of pitch: waveform-similarity overlap-add (WSOLA) over one chunk of mono audio, the same answer for the same samples on every backend.
// Example: let faster = tenta_tts::timescale::hasten(&samples, 44_100, 1.5);
// =============================================================================

//! **Why this is here.** A Supertonic voice asked to speak much faster than it was tuned for fills
//! its whole window with speech and is cut at the window's end while it still sounds (measured:
//! `evidence/TF-P02-082/built-in-voice-20261128.md`). A chunk of a voice whose own pace is faster
//! than the model's, which still ends that way after the time and the draws it is given
//! (`supertonic::synthesize`), is spoken at the model's pace, where every chunk ends in silence,
//! and its audio is shortened here.
//!
//! **The method** is WSOLA (Verhelst and Roelands, 1993), written from its definition: windows of
//! [`WINDOW_MILLIS`] are laid half a window apart in the answer; the window for each place is taken
//! from the input near where the pace says, at the offset within [`SEARCH_MILLIS`] whose samples
//! best continue the window laid before it, so periods of the voice meet in phase. The search looks
//! first over every fourth sample at every fourth offset, then at every offset around the best
//! over every sample; its products are summed in lanes, which are their definition, and the first
//! look's candidates are sized from one running sum of squares. Hann windows
//! half a window apart sum to one; the two ends, where one window lies alone, are divided by the
//! weight actually laid.
//!
//! The answer is a function of the chunk's samples, the sample rate and the pace alone.

/// The length of a window.
pub const WINDOW_MILLIS: usize = 30;
/// How far from its place a window may be taken, either way.
pub const SEARCH_MILLIS: usize = 10;
/// The fastest pace this is held to by its tests: a faster one is answered at this one.
pub const MOST_PACE: f32 = 2.0;
/// The search first looks at every fourth offset over every fourth sample, then at every offset around the best over every sample.
const COARSE: usize = 4;

/// The lanes a product is summed in.
const PRODUCT_LANES: usize = 8;

/// **The sum of the products of two stretches**, in [`PRODUCT_LANES`] partial sums over the whole groups of that many, added in order, and the rest
/// one by one. The lanes are the definition (a compiler lays them in one register, and the answer is the same bits where it does not). Of
/// two stretches of different lengths, the longer is read as far as the shorter.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let shorter = a.len().min(b.len());
    let (a, b) = (a.get(..shorter).unwrap_or(a), b.get(..shorter).unwrap_or(b));
    let mut lanes = [0.0_f32; PRODUCT_LANES];
    let (a_groups, a_rest) = a.as_chunks::<PRODUCT_LANES>();
    let (b_groups, b_rest) = b.as_chunks::<PRODUCT_LANES>();
    for (x, y) in a_groups.iter().zip(b_groups) {
        for ((lane, p), q) in lanes.iter_mut().zip(x).zip(y) {
            *lane += p * q;
        }
    }
    let mut sum = lanes.iter().sum::<f32>();
    for (p, q) in a_rest.iter().zip(b_rest) {
        sum += p * q;
    }
    sum
}

/// How well a candidate continues a template: their product over the candidate's size, so a loud stretch is not preferred for being loud.
fn likeness(cross: f32, energy: f32) -> f32 {
    cross / (energy.max(0.0) + 1.0e-9).sqrt()
}

/// **`samples` spoken `pace` times faster at the same pitch.** A pace of one or less, or audio shorter than two windows, is answered as it
/// is: this shortens, it does not stretch. The first window is the input's first and the last window its last, so nothing at either end is
/// left out.
#[must_use]
pub fn hasten(samples: &[f32], sample_rate: u32, pace: f32) -> Vec<f32> {
    let window = (sample_rate as usize * WINDOW_MILLIS / 1_000) & !1;
    let search = sample_rate as usize * SEARCH_MILLIS / 1_000;
    let hop = window / 2;
    if !pace.is_finite() || pace <= 1.0 || window < 2 * COARSE || samples.len() < 2 * window {
        return samples.to_vec();
    }
    let pace = pace.min(MOST_PACE);
    let last_start = samples.len() - window;
    let length = (samples.len() as f64 / f64::from(pace)).round() as usize;
    let frames = (length.saturating_sub(window).div_ceil(hop) + 1).max(2);
    let hann: Vec<f32> = (0..window)
        .map(|k| {
            let phase = std::f64::consts::TAU * k as f64 / window as f64;
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect();
    let total = (frames - 1) * hop + window;
    let mut out = vec![0.0_f32; total];
    let mut weight = vec![0.0_f32; total];
    // every COARSE-th sample, and the sums of their squares up to each: the first look is over these
    let thinned: Vec<f32> = samples.iter().step_by(COARSE).copied().collect();
    let mut squares = Vec::with_capacity(thinned.len() + 1);
    let mut running = 0.0_f64;
    squares.push(running);
    for value in &thinned {
        running += f64::from(*value) * f64::from(*value);
        squares.push(running);
    }
    let thin_window = window / COARSE;
    let mut thin_template = vec![0.0_f32; thin_window];
    let mut taken = 0_usize;
    for frame in 0..frames {
        let place = ((frame * hop) as f64 * f64::from(pace)).round() as usize;
        let place = place.min(last_start);
        let start = if frame == 0 {
            0
        } else if frame + 1 == frames {
            // the input's end is the answer's end
            last_start
        } else {
            // what would follow the window laid before, had nothing been left out
            let natural = (taken + hop).min(last_start);
            let template = samples.get(natural..natural + window).unwrap_or(&[]);
            let low = place.saturating_sub(search);
            let high = (place + search).min(last_start);
            // the first look: the offsets that are whole thinned samples, over the thinned samples
            for (slot, value) in thin_template
                .iter_mut()
                .zip(template.iter().step_by(COARSE))
            {
                *slot = *value;
            }
            let mut best = (f32::NEG_INFINITY, low);
            let mut thin = low.div_ceil(COARSE);
            while thin * COARSE <= high {
                if let (Some(candidate), Some(from), Some(to)) = (
                    thinned.get(thin..thin + thin_window),
                    squares.get(thin),
                    squares.get(thin + thin_window),
                ) {
                    let score = likeness(dot(&thin_template, candidate), (to - from) as f32);
                    if score > best.0 {
                        best = (score, thin * COARSE);
                    }
                }
                thin += 1;
            }
            // the second look: every offset around the best, over every sample
            let first = best.1.saturating_sub(COARSE - 1).max(low);
            let last = (best.1 + COARSE - 1).min(high);
            let mut best = (f32::NEG_INFINITY, first);
            for at in first..=last {
                let candidate = samples.get(at..at + window).unwrap_or(&[]);
                let score = likeness(dot(template, candidate), dot(candidate, candidate));
                if score > best.0 {
                    best = (score, at);
                }
            }
            best.1
        };
        taken = start;
        let source = samples.get(start..start + window).unwrap_or(&[]);
        let at = frame * hop;
        if let (Some(into), Some(weights)) = (
            out.get_mut(at..at + window),
            weight.get_mut(at..at + window),
        ) {
            for (((o, w), s), h) in into.iter_mut().zip(weights).zip(source).zip(&hann) {
                *o += s * h;
                *w += h;
            }
        }
    }
    for (o, w) in out.iter_mut().zip(&weight) {
        if *w > 1.0e-3 {
            *o /= w;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 44_100;

    fn tone(hertz: f32, seconds: f32) -> Vec<f32> {
        (0..(seconds * RATE as f32) as usize)
            .map(|k| (std::f32::consts::TAU * hertz * k as f32 / RATE as f32).sin() * 0.5)
            .collect()
    }

    /// Zero crossings a second: twice a pure tone's frequency.
    fn crossings_a_second(samples: &[f32]) -> f32 {
        let crossings = samples
            .windows(2)
            .filter(|pair| (pair[0] < 0.0) != (pair[1] < 0.0))
            .count();
        crossings as f32 * RATE as f32 / samples.len() as f32
    }

    /// **A tone is shorter by the pace and keeps its pitch and its level.**
    ///
    /// **Mutations (run):** the window taken at its place with no search: the periods meet out of phase and the level falls where two
    /// windows meet. The first look answering the lowest offset whatever it found: the same.
    #[test]
    fn a_tone_is_shorter_and_keeps_its_pitch() {
        for (hertz, pace) in [
            (110.0_f32, 1.5_f32),
            (233.0, 1.5),
            (440.0, 1.5),
            (110.0, MOST_PACE),
            (233.0, MOST_PACE),
        ] {
            let input = tone(hertz, 2.0);
            let output = hasten(&input, RATE, pace);
            let expected = (input.len() as f32 / pace) as usize;
            assert!(output.len().abs_diff(expected) <= 1_322, "{hertz} {pace}");
            let pitch = crossings_a_second(&output) / 2.0;
            assert!(
                (pitch - hertz).abs() < hertz * 0.01,
                "{hertz} {pace}: {pitch}"
            );
            // the level of a steady tone is kept: no beat where two windows meet
            let middle = &output[RATE as usize / 4..output.len() - RATE as usize / 4];
            for part in middle.chunks(RATE as usize / 100) {
                let peak = part.iter().fold(0.0_f32, |p, v| p.max(v.abs()));
                assert!((0.45..=0.55).contains(&peak), "{hertz} {pace}: {peak}");
            }
        }
        // a pace past the fastest tested is answered at the fastest tested
        let input = tone(233.0, 1.0);
        assert_eq!(hasten(&input, RATE, 100.0), hasten(&input, RATE, MOST_PACE));
    }

    /// **The product is the plain sum of the products**, whole groups and the rest alike (small whole numbers, so every order is exact).
    ///
    /// **Mutation (run):** the rest past the last whole group left out.
    #[test]
    fn a_product_is_the_sum_of_the_products() {
        for length in [0_usize, 1, 7, 8, 9, 19, 64, 331] {
            let a: Vec<f32> = (0..length).map(|k| (k % 13) as f32 - 6.0).collect();
            let b: Vec<f32> = (0..length).map(|k| (k % 7) as f32 - 3.0).collect();
            let plain: f32 = a.iter().zip(&b).map(|(p, q)| p * q).sum();
            assert_eq!(dot(&a, &b), plain, "{length}");
        }
        // the longer of two is read as far as the shorter: nothing is paired out of place
        let (short, long) = ([1.0_f32; 9], [2.0_f32; 17]);
        assert_eq!(dot(&short, &long), 18.0);
        assert_eq!(dot(&long, &short), 18.0);
    }

    /// **Mutation (run):** the windows taken a hop apart whatever the pace: the answer is the beginning of the input, and what ended in
    /// silence ends in the tone.
    #[test]
    fn silence_stays_silent_and_a_pace_of_one_changes_nothing() {
        let input = tone(200.0, 1.0);
        assert_eq!(hasten(&input, RATE, 1.0), input);
        assert_eq!(hasten(&input, RATE, 0.5), input);
        assert_eq!(hasten(&input, RATE, f32::NAN), input);
        assert_eq!(hasten(&input[..100], RATE, 1.5), &input[..100]);
        let quiet = vec![0.0_f32; RATE as usize];
        let output = hasten(&quiet, RATE, 1.5);
        assert!(output.iter().all(|v| *v == 0.0));
        assert!(output.len().abs_diff(RATE as usize * 2 / 3) <= 2 * 1_322);
        // speech that ends in silence still ends in silence, and what came first still comes first
        let mut speech = tone(150.0, 1.0);
        speech.extend(vec![0.0_f32; RATE as usize / 2]);
        let output = hasten(&speech, RATE, 1.5);
        let tail = &output[output.len() - RATE as usize / 10..];
        assert!(tail.iter().all(|v| v.abs() < 1.0e-3));
        assert!(output[..RATE as usize / 2].iter().any(|v| v.abs() > 0.4));
        // the input's last window is the answer's last: the end of a sound that runs to the very end comes back sample for sample
        // (mutation run: the last window searched for like any other, and the end is another stretch of the tone)
        let ending = tone(137.0, 1.0);
        let output = hasten(&ending, RATE, 1.5);
        let (from_input, from_output) = (
            &ending[ending.len() - 400..ending.len() - 40],
            &output[output.len() - 400..output.len() - 40],
        );
        for (given, answered) in from_input.iter().zip(from_output) {
            assert!((given - answered).abs() < 1.0e-4, "{given} {answered}");
        }
    }
}
