// =============================================================================
// File: flow.rs
// Description: VoxCPM2's per-patch arithmetic every backend shares: the flow's (t, dt) walk, the CFG-Zero* mix, FSQ, the noise of a patch, and the request's patch bounds (ADR-0071).
// Example: let steps = tenta_tts::voxcpm2::flow::schedule(10);
// =============================================================================

use crate::noise::normal;

/// The patches a request is never stopped before: a stop flag counts only past this patch (upstream's `min_len`).
pub const DEFAULT_MIN_PATCHES: u32 = 2;

/// The guidance scale a request runs at unless it says otherwise (upstream's `cfg_value`).
pub const DEFAULT_CFG: f32 = 2.0;

/// The flow steps a request runs unless it says otherwise (upstream's `inference_timesteps`).
pub const DEFAULT_STEPS: u32 = 10;

/// The most flow steps a schedule may have (`SpeechPatchesInfoRepr::max_steps`).
pub const MAX_STEPS: u32 = 32;

/// Upstream's sway coefficient: the grid `u` is bent to `u + c (cos(pi u / 2) - 1 + u)`.
const SWAY: f64 = 1.0;

/// The share of the grid's points whose velocity is zero under CFG-Zero\* (`max(1, int(points x 0.04))`).
const ZERO_INIT_SHARE: f64 = 0.04;

/// **One step of the flow**: the device runs `x -= dt v` with `v` the CFG-Zero\* mix of the pass pair at `t`, or zero
/// where `guided` is false.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EulerStep {
    pub t: f32,
    pub dt: f32,
    pub guided: bool,
}

/// **The flow of `steps` steps, walked as upstream walks it** (`UnifiedCFM::forward` and `solve_euler`).
///
/// The grid is `u_k = 1 - k / steps` bent by the sway, computed in `f64` and rounded to `f32`; the walk is then `f32`
/// arithmetic: `t` starts at the grid's first point, `dt` is the first gap, and after each step `t -= dt` and the next
/// `dt` is `t` less the next point. The first `max(1, int((steps + 1) x 0.04))` steps are unguided. Upstream computes the
/// same walk in the model's dtype; comparisons inject this one.
#[must_use]
pub fn schedule(steps: u32) -> Vec<EulerStep> {
    assert!((1..=MAX_STEPS).contains(&steps), "a flow of {steps} steps");
    let points = steps as usize + 1;
    let grid: Vec<f32> = (0..points)
        .map(|k| {
            let u = 1.0 - k as f64 / f64::from(steps);
            (u + SWAY * ((std::f64::consts::FRAC_PI_2 * u).cos() - 1.0 + u)) as f32
        })
        .collect();
    let zero_init = ((points as f64 * ZERO_INIT_SHARE) as usize).max(1);
    // the grid's first point, then each step's gap to the point after it, taken from the walked `t` as upstream does
    let mut t = grid.first().copied().unwrap_or(0.0);
    let mut walk = Vec::with_capacity(steps as usize);
    let mut dt = grid.get(1).map_or(0.0, |next| t - next);
    for (step, next_after) in
        (1..points).zip(grid.iter().skip(2).map(Some).chain(std::iter::repeat(None)))
    {
        walk.push(EulerStep {
            t,
            dt,
            guided: step > zero_init,
        });
        t -= dt;
        if let Some(point) = next_after {
            dt = t - point;
        }
    }
    walk
}

/// **The CFG-Zero\* mix** of one row's conditional and unconditional velocities, the scalar definition: `s* = <c, u> /
/// (|u|^2 + 1e-8)` summed in `f32` in ascending element order, then `v = u s* + cfg (c - u s*)` element by element.
pub fn cfg_zero_star(conditional: &[f32], unconditional: &[f32], cfg: f32, velocity: &mut [f32]) {
    assert!(conditional.len() == unconditional.len() && velocity.len() == conditional.len());
    let (mut dot, mut norm) = (0.0f32, 0.0f32);
    for (&c, &u) in conditional.iter().zip(unconditional) {
        dot += c * u;
        norm += u * u;
    }
    let scale = dot / (norm + 1e-8);
    for ((v, &c), &u) in velocity.iter_mut().zip(conditional).zip(unconditional) {
        let base = u * scale;
        *v = base + cfg * (c - base);
    }
}

/// **FSQ's rounding of one element** after its `tanh`: `round_ties_even(x scale) / scale` (PyTorch's `round`).
#[must_use]
pub fn fsq_round(activated: f32, scale: f32) -> f32 {
    (activated * scale).round_ties_even() / scale
}

/// **A patch's starting noise**: element `e` (channel `e / frames`, frame `e % frames`) is
/// [`normal`]`(seed, patch, e)`; the host draws it and the device reads it.
pub fn patch_noise(seed: u64, patch: u32, noise: &mut [f32]) {
    for (element, value) in noise.iter_mut().enumerate() {
        *value = normal(seed, patch, element as u64);
    }
}

/// **The most patches a request makes**: `min(int(6 x target text tokens) + 10, model's limit)`, upstream's cap with its
/// ratio threshold of 6.
#[must_use]
pub fn max_patches(target_text_tokens: usize, model_limit: u32) -> u32 {
    let cap = target_text_tokens.saturating_mul(6).saturating_add(10);
    u32::try_from(cap).unwrap_or(u32::MAX).min(model_limit)
}

/// **Whether a request ends after patch `patch`**: its stop head chose to stop past `min_patches`, or the patch is its
/// last one.
#[must_use]
pub const fn stops(patch: u32, stop_chosen: bool, min_patches: u32, max_patches: u32) -> bool {
    (stop_chosen && patch > min_patches) || patch + 1 >= max_patches
}

/// **Whether a patch held no number** (group 51's `SPEECH_STOP_NO_NUMBER`, ADR-0013 amendment of 2026-12-17 on speech
/// patches, its note of 2026-12-18): the stop logits that decided it, or any of its samples, not finite. A choice over
/// a NaN is no choice (`stop_logits[1] > stop_logits[0]` is false, so the seat would speak to its last patch), so every
/// backend answers such a row as no number, its seat ended, and writes none of its samples.
#[must_use]
pub fn holds_no_number(stop_logits: [f32; 2], samples: &[f32]) -> bool {
    !stop_logits
        .iter()
        .chain(samples)
        .all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_patch_holds_no_number_where_a_stop_logit_or_a_sample_is_not_finite() {
        assert!(!holds_no_number([0.5, -1.0], &[0.0, 1.0, -0.25]));
        assert!(holds_no_number([f32::NAN, 0.0], &[0.0]));
        assert!(holds_no_number([0.0, f32::INFINITY], &[0.0]));
        assert!(holds_no_number([0.0, 1.0], &[0.0, f32::NAN]));
        assert!(holds_no_number([0.0, 1.0], &[f32::NEG_INFINITY]));
    }

    #[test]
    fn ten_steps_walk_upstreams_grid_and_skip_one() {
        let walk = schedule(10);
        assert_eq!(walk.len(), 10);
        assert!(!walk[0].guided && walk[1..].iter().all(|step| step.guided));
        // the walk starts at the bent grid's 1 and its steps add up to it, down to the grid's 0
        assert_eq!(walk[0].t, 1.0);
        let total: f32 = walk.iter().map(|step| step.dt).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        // the sway bends the grid toward the noisy end: the first gap is the smallest
        assert!(walk[0].dt < walk[9].dt);
        // every step's t is the previous step's t less its dt
        for pair in walk.windows(2) {
            assert_eq!(pair[1].t, pair[0].t - pair[0].dt);
        }
    }

    #[test]
    fn the_zero_init_steps_follow_the_share() {
        assert_eq!(schedule(1).iter().filter(|step| !step.guided).count(), 1);
        assert_eq!(schedule(24).iter().filter(|step| !step.guided).count(), 1);
        assert_eq!(schedule(25).iter().filter(|step| !step.guided).count(), 1);
        assert_eq!(schedule(32).iter().filter(|step| !step.guided).count(), 1);
    }

    #[test]
    fn cfg_zero_star_is_its_formula() {
        let (c, u) = ([1.0f32, 2.0, -1.0], [0.5f32, 1.0, 0.0]);
        let mut v = [0.0f32; 3];
        cfg_zero_star(&c, &u, 2.0, &mut v);
        let scale = (0.5f32 + 2.0) / (1.25 + 1e-8);
        for i in 0..3 {
            let base = u[i] * scale;
            assert_eq!(v[i], base + 2.0 * (c[i] - base));
        }
    }

    #[test]
    fn fsq_rounds_half_to_even() {
        assert_eq!(fsq_round(0.25, 2.0), 0.0);
        assert_eq!(fsq_round(0.75, 2.0), 1.0);
        assert_eq!(fsq_round(-0.25, 2.0), 0.0);
        assert_eq!(fsq_round(-1.0, 9.0), -1.0);
    }

    #[test]
    fn the_cap_and_the_stop_follow_upstream() {
        assert_eq!(max_patches(5, 2000), 40);
        assert_eq!(max_patches(1000, 2000), 2000);
        assert!(!stops(2, true, 2, 40));
        assert!(stops(3, true, 2, 40));
        assert!(stops(39, false, 2, 40));
        assert!(!stops(38, false, 2, 40));
    }

    #[test]
    fn a_patchs_noise_is_its_seed_and_patch_alone() {
        let (mut a, mut b) = ([0.0f32; 256], [0.0f32; 256]);
        patch_noise(7, 3, &mut a);
        patch_noise(7, 3, &mut b);
        assert_eq!(a, b);
        patch_noise(7, 4, &mut b);
        assert_ne!(a, b);
        assert_eq!(a[5], normal(7, 3, 5));
    }
}
