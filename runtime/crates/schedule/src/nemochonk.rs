// =============================================================================
// File: nemochonk.rs
// Description: Nano Preview class-7 router and latent reduction in gate order.
// Example: let (experts, weights) = expert_route(&logits, &bias)?;
// =============================================================================

use crate::routed::ranks_above;
use tenta_execution_artifact::{NEMOCHONK_EXPERT_SCALE, NEMOCHONK_EXPERTS as EXPERTS};

const PICKS: usize = 10;
const LATENT: usize = 768;

/// The correction bias participates only in selection. Keep the ten scores in
/// descending corrected order, breaking ties by lower global expert ID. The
/// weighting step uses the original sigmoid probabilities in that same order.
#[must_use]
pub fn expert_route(logits: &[f32], bias: &[f32]) -> Option<([usize; PICKS], [f32; PICKS])> {
    if logits.len() != EXPERTS || bias.len() != EXPERTS {
        return None;
    }
    let mut best = [(usize::MAX, f32::NEG_INFINITY, 0f32); PICKS];
    for (id, (&x, &correction)) in logits.iter().zip(bias).enumerate() {
        if !x.is_finite() || !correction.is_finite() {
            return None;
        }
        let probability = (1.0 + (-x).exp()).recip();
        let corrected = probability + correction;
        let mut candidate = (id, corrected, probability);
        for slot in &mut best {
            if ranks_above((candidate.0, candidate.1), (slot.0, slot.1)) {
                std::mem::swap(slot, &mut candidate);
            }
        }
    }
    let mass = best
        .iter()
        .fold(0f32, |sum, entry| sum + entry.2)
        .max(f32::from_bits(0x3880_0000));
    Some((
        best.map(|entry| entry.0),
        best.map(|entry| entry.2 * NEMOCHONK_EXPERT_SCALE / mass),
    ))
}

/// Inputs must already be scattered to the original ten selection slots.
/// Reduce before the routed RMS normalization and expansion to hidden width.
#[must_use]
pub fn combine_latent(weights: &[f32; PICKS], ordered: &[&[f32]; PICKS]) -> Option<[f32; LATENT]> {
    let mut latent = [0f32; LATENT];
    for (&weight, row) in weights.iter().zip(ordered) {
        if row.len() != LATENT || !weight.is_finite() || weight < 0. {
            return None;
        }
        for (sum, &v) in latent.iter_mut().zip(*row) {
            *sum += v * weight;
        }
    }
    latent.iter().all(|v| v.is_finite()).then_some(latent)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correction_selects_but_never_weights() {
        let mut bias = [0f32; 512];
        bias[511] = 2.;
        bias[508] = 1.;
        let mut logits = [0f32; 512];
        logits[511] = -1000.;
        let (ids, w) = expert_route(&logits, &bias).unwrap();
        assert_eq!(ids, [511, 508, 0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(w[0], 0.);
        assert_eq!(w[1..], [0.5 * 3.16 / 4.5; 9]);
        let (ids, w) = expert_route(&[-1000.; 512], &[0.; 512]).unwrap();
        assert_eq!(ids, std::array::from_fn(|i| i));
        assert_eq!(w, [0.; 10]);
        let (_, tiny) = expert_route(&[-18.; 512], &[0.; 512]).unwrap();
        assert_eq!(
            tiny,
            [(1. + 18f32.exp()).recip() * 3.16 / 16384f32.recip(); 10]
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            logits[333] = bad;
            assert!(expert_route(&logits, &bias).is_none());
            assert!(expert_route(&bias, &logits).is_none());
        }
        assert!(expert_route(&[0.; 511], &bias).is_none());
        assert!(expert_route(&[0.; 512], &[0.; 513]).is_none());
    }
    #[test]
    fn ranked_results_are_reduced_in_original_selection_order() {
        let mut rows = [[0f32; 768]; 10];
        rows[0].fill(1e20);
        rows[1].fill(-1e20);
        rows[2].fill(3.);
        let mut view = rows.each_ref().map(|r| &r[..]);
        assert_eq!(combine_latent(&[1.; 10], &view).unwrap(), [3.; 768]);
        view.swap(1, 2);
        assert_eq!(combine_latent(&[1.; 10], &view).unwrap(), [0.; 768]);
        view[8] = &[0.; 767];
        assert!(combine_latent(&[1.; 10], &view).is_none());
        view[8] = &[f32::NAN; 768];
        assert!(combine_latent(&[0.; 10], &view).is_none());
        assert!(combine_latent(&[2.; 10], &[&[f32::MAX; 768]; 10]).is_none());
    }
}
