// =============================================================================
// File: nemochonk.rs
// Description: Nano Preview class-7 router and latent reduction in gate order.
// Example: let (experts, weights) = expert_route(&logits, &bias)?;
// =============================================================================

use crate::routed::ranks_above;
use tenta_execution_artifact::{NEMOCHONK_EXPERT_SCALE, NEMOCHONK_EXPERTS as EXPERTS};

mod clock;
mod crew;
mod loans;
mod rows;
pub use clock::{BlockTimes, Clock, WalkRows, feed_forward};
pub use crew::{Alone, Crew, hand_out};
pub use loans::{gives_prefixes_for, writes_two_blocks};
pub use rows::{
    RowOperators, RowSpace, advance_rows, prompt_cuts, route_rows, routed_rows, target_rows,
};

/// The positions a snapshot of a seat ends on a multiple of.
pub const SNAPSHOT_GRID: u64 = 32;
/// The positions under a prompt's end that a kept snapshot leaves out at least: an answer the server opens itself (an empty
/// thought, a demanded call) opens there, and the next prompt does not contain it.
const ANSWER_OPENING: u64 = 16;

/// **The one position inside a prompt at which a device keeps its seat's state while it reads on**, from the prompt's end
/// alone, which every call of the prompt names: the host asks for that snapshot once the prompt's rows are written, and for
/// no other inside a call. `None` for a prompt too short for one.
#[must_use]
pub const fn kept_snapshot(prompt_end: u64) -> Option<u64> {
    let point = prompt_end.saturating_sub(ANSWER_OPENING) / SNAPSHOT_GRID * SNAPSHOT_GRID;
    if point == 0 { None } else { Some(point) }
}

/// Experts that a row takes.
pub const PICKS: usize = 10;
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
        // IDs arrive in increasing order, so a tie cannot displace the last pick.
        // Only move the suffix that a new winner actually displaces.
        if corrected <= best[PICKS - 1].1 {
            continue;
        }
        let mut at = PICKS - 1;
        while at > 0 {
            let previous = *best.get(at - 1)?;
            if !ranks_above((id, corrected), (previous.0, previous.1)) {
                break;
            }
            *best.get_mut(at)? = previous;
            at -= 1;
        }
        *best.get_mut(at)? = (id, corrected, probability);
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

const STREAM_WIDTH: usize = 3072;

type Hidden = [f32; STREAM_WIDTH];

fn finite(row: &[f32]) -> bool {
    row.iter().fold(true, |all, v| all & v.is_finite())
}

/// Read all three original streams before any residual write. For routed
/// blocks save the expert shortcut this way before the attention update.
/// Call again on the updated streams for the shared feed-forward branch.
#[must_use]
pub fn read_streams(
    streams: [&[f32]; 3],
    coefficients: &[f32],
    gain: &[f32],
) -> Option<[f32; STREAM_WIDTH]> {
    let mut result = [0.; STREAM_WIDTH];
    mix_streams(streams, coefficients, &mut result)?;
    normalize_hidden(result, gain)
}

fn mix_streams(streams: [&[f32]; 3], coefficients: &[f32], result: &mut Hidden) -> Option<()> {
    let [a, b, c] = streams;
    let &[x, y, z] = coefficients else {
        return None;
    };
    if streams.iter().any(|row| row.len() != STREAM_WIDTH) {
        return None;
    }
    for (out, ((u, v), w)) in result.iter_mut().zip(a.iter().zip(b).zip(c)) {
        *out = x * u + y * v + z * w;
    }
    Some(())
}

fn normalize_hidden(result: [f32; STREAM_WIDTH], gain: &[f32]) -> Option<[f32; STREAM_WIDTH]> {
    let mut rows = [result];
    normalize_rows(&mut rows, gain)?;
    let [result] = rows;
    Some(result)
}

/// Normalize independent rows side by side. Each energy is that row's own
/// sum in column order. Walking the rows together keeps one addition from
/// waiting for the previous one of the same row.
fn normalize_rows<const N: usize>(rows: &mut [Hidden; N], gain: &[f32]) -> Option<()> {
    if gain.len() != STREAM_WIDTH {
        return None;
    }
    let mut energies = [0f32; N];
    for column in 0..STREAM_WIDTH {
        for (energy, row) in energies.iter_mut().zip(rows.iter()) {
            let value = row.get(column)?;
            *energy += value * value;
        }
    }
    for (row, energy) in rows.iter_mut().zip(energies) {
        if !energy.is_finite() {
            return None;
        }
        let scale = (energy / STREAM_WIDTH as f32 + 1e-5).sqrt().recip();
        for (out, g) in row.iter_mut().zip(gain) {
            *out = *out * scale * g;
        }
        if !finite(row) {
            return None;
        }
    }
    Some(())
}

/// Compute three new residuals from a single snapshot. GGUF stores the three
/// source coefficients for one destination contiguously. No destination
/// observes a partially updated stream.
#[must_use]
pub fn write_streams(
    streams: [&[f32]; 3],
    mix: &[f32],
    gain: &[f32],
    update: &[f32],
) -> Option<[[f32; STREAM_WIDTH]; 3]> {
    let mut result = [[0.; STREAM_WIDTH]; 3];
    for (row, stream) in result.iter_mut().zip(streams) {
        *row = stream.try_into().ok()?;
    }
    write_row(result.each_mut(), mix, gain, update)?;
    Some(result)
}

fn write_row(streams: [&mut Hidden; 3], mix: &[f32], gain: &[f32], update: &[f32]) -> Option<()> {
    let &[ax, ay, az, bx, by, bz, cx, cy, cz] = mix else {
        return None;
    };
    let &[ga, gb, gc] = gain else {
        return None;
    };
    if update.len() != STREAM_WIDTH {
        return None;
    }
    let [a, b, c] = streams;
    for (((a, b), c), delta) in a.iter_mut().zip(b.iter_mut()).zip(c.iter_mut()).zip(update) {
        let (u, v, w) = (*a, *b, *c);
        *a = ax * u + ay * v + az * w + ga * delta;
        *b = bx * u + by * v + bz * w + gb * delta;
        *c = cx * u + cy * v + cz * w + gc * delta;
    }
    (finite(a) & finite(b) & finite(c)).then_some(())
}

/// Advance one independent token through the metadata-14 target. The caller
/// supplies immutable per-layer vectors and the resident operators. A failed
/// operator may already have updated the recurrent or KV state. The caller
/// must invalidate that step before admitting another token on its seat.
pub fn target_hidden<'a, E>(
    embedding: &[f32],
    vector: impl Fn(Option<usize>, &'static str) -> Result<&'a [f32], E>,
    mut attention: impl FnMut(usize, bool, &[f32]) -> Result<Vec<f32>, E>,
    mut feed_forward: impl FnMut(usize, &[f32], Option<&[f32]>) -> Result<Vec<f32>, E>,
    invalid: impl Fn() -> E,
) -> Result<[f32; STREAM_WIDTH], E> {
    let source: &[f32; STREAM_WIDTH] = embedding.try_into().map_err(|_| invalid())?;
    let mut streams = [*source; 3];
    for id in 0..40 {
        let (sparse, ff) = tenta_execution_artifact::nemochonk_branches(id).ok_or_else(&invalid)?;
        let get = |key| vector(Some(id), key);
        let incoming = streams.each_ref().map(|row| row.as_slice());
        let x = read_streams(
            incoming,
            get("hc_attn_read.weight")?,
            get("attn_norm.weight")?,
        )
        .ok_or_else(&invalid)?;
        let shortcut = if ff == 2 {
            Some(
                read_streams(
                    incoming,
                    get("hc_moe_read.weight")?,
                    get("ffn_pre_exp_norm.weight")?,
                )
                .ok_or_else(&invalid)?,
            )
        } else {
            None
        };
        let update = attention(id, sparse, &x)?;
        streams = write_streams(
            incoming,
            get("hc_attn_mix.weight")?,
            get("hc_attn_write.weight")?,
            &update,
        )
        .ok_or_else(&invalid)?;
        if ff != 0 {
            let current = streams.each_ref().map(|row| row.as_slice());
            let y = read_streams(current, get("hc_ffn_read.weight")?, get("ffn_norm.weight")?)
                .ok_or_else(&invalid)?;
            let update = feed_forward(id, &y, shortcut.as_ref().map(|r| r.as_slice()))?;
            streams = write_streams(
                current,
                get("hc_ffn_mix.weight")?,
                get("hc_ffn_write.weight")?,
                &update,
            )
            .ok_or_else(&invalid)?;
        }
    }
    read_streams(
        streams.each_ref().map(|row| row.as_slice()),
        vector(None, "hc_head_read.weight")?,
        vector(None, "output_norm.weight")?,
    )
    .ok_or_else(invalid)
}

/// Evaluate one Nano proposal row. The first token uses a zero prior. Committed
/// inputs use the previous target readout. A speculative extension instead
/// feeds back this function's result until the target verifies the branch.
/// Discard speculative cache rows and replay committed inputs with target
/// readouts before resuming. After attention starts an error may have changed
/// the cache, so the caller must fence the affected state.
pub fn mtp_hidden<'a, E>(
    embedding: &[f32],
    previous: &[f32],
    gain: impl Fn(&'static str) -> Result<&'a [f32], E>,
    project: impl FnOnce(&[f32]) -> Result<[f32; STREAM_WIDTH], E>,
    attend: impl FnOnce(&[f32; STREAM_WIDTH]) -> Result<[f32; STREAM_WIDTH], E>,
    experts: impl FnOnce(&[f32; STREAM_WIDTH], &[f32; STREAM_WIDTH]) -> Result<[f32; STREAM_WIDTH], E>,
    invalid: impl Fn() -> E,
) -> Result<[f32; STREAM_WIDTH], E> {
    let get = |name| {
        let values = gain(name)?;
        if values.len() != STREAM_WIDTH || values.iter().any(|x| !x.is_finite()) {
            return Err(invalid());
        }
        Ok(values)
    };
    let mut joined = [0.; 2 * STREAM_WIDTH];
    let (e, h) = joined.split_at_mut(STREAM_WIDTH);
    e.copy_from_slice(
        &normalize_hidden(
            embedding.try_into().map_err(|_| invalid())?,
            get("nextn.enorm.weight")?,
        )
        .ok_or_else(&invalid)?,
    );
    h.copy_from_slice(
        &normalize_hidden(
            previous.try_into().map_err(|_| invalid())?,
            get("nextn.hnorm.weight")?,
        )
        .ok_or_else(&invalid)?,
    );
    let attention_gain = get("attn_norm.weight")?;
    let shortcut_gain = get("ffn_pre_exp_norm.weight")?;
    let shared_gain = get("ffn_norm.weight")?;
    let output_gain = get("nextn.shared_head_norm.weight")?;
    let mut residual = project(&joined)?;
    let query = normalize_hidden(residual, attention_gain).ok_or_else(&invalid)?;
    let shortcut = normalize_hidden(residual, shortcut_gain).ok_or_else(&invalid)?;
    for (x, y) in residual.iter_mut().zip(attend(&query)?) {
        *x += y;
    }
    let shared = normalize_hidden(residual, shared_gain).ok_or_else(&invalid)?;
    for (x, y) in residual.iter_mut().zip(experts(&shared, &shortcut)?) {
        *x += y;
    }
    normalize_hidden(residual, output_gain).ok_or_else(invalid)
}

/// Weight one row's picks in gate order, then normalize the complete sum once.
#[must_use]
pub fn normalized_latent(
    weights: &[f32; PICKS],
    ordered: &[&[f32]; PICKS],
    gain: &[f32],
) -> Option<[f32; LATENT]> {
    if gain.len() != LATENT {
        return None;
    }
    let mut latent = combine_latent(weights, ordered)?;
    let energy = latent.iter().map(|x| x * x).sum::<f32>();
    if !energy.is_finite() {
        return None;
    }
    let scale = (energy / LATENT as f32 + 1e-5).sqrt().recip();
    for (x, g) in latent.iter_mut().zip(gain) {
        *x = *x * scale * g;
    }
    latent.iter().all(|x| x.is_finite()).then_some(latent)
}

/// Restore the routed shortcut after the selected down projections. Each
/// input is in global gate order. Normalize once after weighting, then
/// project back to the residual width and add the shared branch.
pub fn routed_output<E>(
    weights: &[f32; PICKS],
    ordered: &[&[f32]; PICKS],
    gain: &[f32],
    shared: &[f32],
    project: impl FnOnce(&[f32; LATENT]) -> Result<Vec<f32>, E>,
    invalid: impl Fn() -> E,
) -> Result<[f32; STREAM_WIDTH], E> {
    let mut result: [f32; STREAM_WIDTH] = shared.try_into().map_err(|_| invalid())?;
    if !result.iter().all(|v| v.is_finite()) {
        return Err(invalid());
    }
    let latent = normalized_latent(weights, ordered, gain).ok_or_else(&invalid)?;
    let expanded = project(&latent)?;
    if expanded.len() != STREAM_WIDTH {
        return Err(invalid());
    }
    for (dst, y) in result.iter_mut().zip(expanded) {
        *dst += y;
        if !dst.is_finite() {
            return Err(invalid());
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The kept snapshot leaves the answer's opening out, and at most a unit more.
    #[test]
    fn a_kept_snapshot_ends_before_the_answers_opening() {
        assert_eq!([0, 32, 47].map(super::kept_snapshot), [None; 3]);
        for end in 48..5_000 {
            let point = super::kept_snapshot(end).expect("a prompt long enough");
            assert!(point.is_multiple_of(super::SNAPSHOT_GRID));
            assert!((16..48).contains(&(end - point)), "{end}");
        }
    }

    #[test]
    fn mtp_uses_embedding_first_and_the_pre_attention_shortcut() {
        let gains = [1.; STREAM_WIDTH];
        let output = mtp_hidden(
            &[2.; STREAM_WIDTH],
            &[-1.; STREAM_WIDTH],
            |_| Ok(&gains),
            |input| {
                let (e, h) = input.split_at(STREAM_WIDTH);
                assert!(e.iter().all(|&x| x > 0.999 && x < 1.));
                assert!(h.iter().all(|&x| x < -0.999 && x > -1.));
                Ok([1.; STREAM_WIDTH])
            },
            |query| {
                assert!(query.iter().all(|&x| x > 0.99));
                Ok([-2.; STREAM_WIDTH])
            },
            |shared, route| {
                assert!(shared.iter().all(|&x| x < -0.99));
                assert!(route.iter().all(|&x| x > 0.99));
                Ok([3.; STREAM_WIDTH])
            },
            || (),
        )
        .unwrap();
        assert!(output.iter().all(|&x| x > 0.999 && x < 1.));
    }

    #[test]
    fn mtp_refuses_malformed_input_before_state_and_skips_experts_on_failure() {
        let gains = [1.; STREAM_WIDTH];
        for bad in [
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "attn_norm.weight",
            "ffn_pre_exp_norm.weight",
            "ffn_norm.weight",
            "nextn.shared_head_norm.weight",
        ] {
            assert_eq!(
                mtp_hidden(
                    &gains,
                    &gains,
                    |key| Ok(if key == bad { &[] } else { &gains }),
                    |_| panic!("projected despite invalid gain"),
                    |_| panic!(),
                    |_, _| panic!(),
                    || "bad gain"
                ),
                Err("bad gain")
            );
        }
        let call = |error| {
            mtp_hidden(
                &gains,
                &gains,
                |_| Ok(&gains),
                |_| Ok(gains),
                |_| {
                    if error {
                        Err("attention")
                    } else {
                        Ok([f32::INFINITY; STREAM_WIDTH])
                    }
                },
                |_, _| panic!("expert ran after failed attention"),
                || "nonfinite",
            )
        };
        assert_eq!(call(true), Err("attention"));
        assert_eq!(call(false), Err("nonfinite"));
    }

    #[test]
    fn mtp_operator_errors_keep_their_stage() {
        let v = [1.; STREAM_WIDTH];
        assert_eq!(
            mtp_hidden(
                &v,
                &v,
                |_| Ok(&v),
                |_| Err("projection"),
                |_| panic!(),
                |_, _| panic!(),
                || "bad"
            ),
            Err("projection")
        );
        assert_eq!(
            mtp_hidden(
                &v,
                &v,
                |_| Ok(&v),
                |_| Ok(v),
                |_| Ok(v),
                |_, _| Err("experts"),
                || "bad"
            ),
            Err("experts")
        );
    }

    #[test]
    fn route_matches_a_stable_full_sort_at_the_cut() {
        for seed in 0..64 {
            let mut logits = [0.; EXPERTS];
            let mut bias = [0.; EXPERTS];
            for id in 0..EXPERTS {
                let bucket = (id * (seed * 2 + 1) + seed) % 97;
                logits[id] = (bucket as f32 - 48.) / 4.;
                // Force ties between different probabilities and move the cut late.
                bias[id] = match seed % 4 {
                    0 => id as f32,
                    1 => -(id as f32),
                    2 => ((id + seed) % 13) as f32 * 0.125,
                    _ => f32::from(id >= EXPERTS - 12) - (1. + (-logits[id]).exp()).recip(),
                };
            }
            let probabilities = logits.map(|x| (1. + (-x).exp()).recip());
            let corrected = |i: usize| probabilities[i] + bias[i];
            let mut sorted: Vec<_> = (0..EXPERTS).collect();
            sorted.sort_by(|&a, &b| corrected(b).partial_cmp(&corrected(a)).unwrap());
            let (ids, weights) = expert_route(&logits, &bias).unwrap();
            assert_eq!(ids, sorted[..PICKS]);
            let mass = ids.iter().fold(0., |sum, &id| sum + probabilities[id]);
            let expected = ids.map(|id| probabilities[id] * NEMOCHONK_EXPERT_SCALE / mass);
            assert_eq!(weights.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }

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
#[cfg(test)]
mod stream_tests {
    use super::*;
    #[test]
    fn asymmetric_mix_reads_original_sources_and_adds_one_update_per_destination() {
        let src = [[1.; STREAM_WIDTH], [2.; STREAM_WIDTH], [4.; STREAM_WIDTH]];
        let rows = src.each_ref().map(|r| r.as_slice());
        let next = write_streams(
            rows,
            &[0., 1., 0., 0., 0., 1., 2., 3., 5.],
            &[1., -2., 0.],
            &[3.; STREAM_WIDTH],
        )
        .unwrap();
        assert_eq!(
            next,
            [[5.; STREAM_WIDTH], [-2.; STREAM_WIDTH], [28.; STREAM_WIDTH]]
        );
        let mut gain = [1.; STREAM_WIDTH];
        gain[1] = -2.;
        let shortcut = read_streams(rows, &[1., 1., -1.], &gain).unwrap();
        let shared =
            read_streams(next.each_ref().map(|r| r.as_slice()), &[1., 0., 0.], &gain).unwrap();
        assert!((shortcut[0] + 1. / 1.00001f32.sqrt()).abs() < 1e-7);
        assert_eq!(shortcut[1], -2. * shortcut[0]);
        assert!((shared[0] - 5. / 25.00001f32.sqrt()).abs() < 1e-6);
        assert_eq!(
            read_streams(rows, &[2., -1., 0.], &gain).unwrap(),
            [0.; STREAM_WIDTH]
        );
    }
    #[test]
    fn reject_incomplete_or_nonfinite_streams() {
        let row = [1.; STREAM_WIDTH];
        let bad = [&row[..], &row[..], &row[..STREAM_WIDTH - 1]];
        let good = [&row[..]; 3];
        assert!(read_streams(bad, &[1.; 3], &row).is_none());
        assert!(read_streams(good, &[1.; 2], &row).is_none());
        assert!(read_streams(good, &[f32::MAX; 3], &row).is_none());
        assert!(write_streams(bad, &[1.; 9], &[1.; 3], &row).is_none());
        assert!(write_streams(good, &[1.; 8], &[1.; 3], &row).is_none());
        assert!(write_streams(good, &[1.; 9], &[1.; 3], &row[..4]).is_none());
        assert!(write_streams(good, &[1.; 9], &[f32::NAN; 3], &row).is_none());
    }
}
#[cfg(test)]
mod path_tests {
    use super::*;
    fn vector(_: Option<usize>, key: &str) -> Result<&'static [f32], &'static str> {
        match key {
            "hc_attn_read.weight"
            | "hc_ffn_read.weight"
            | "hc_moe_read.weight"
            | "hc_head_read.weight" => Ok(&[1., 0., 0.]),
            "hc_attn_mix.weight" | "hc_ffn_mix.weight" => Ok(&[0.; 9]),
            "hc_attn_write.weight" | "hc_ffn_write.weight" => Ok(&[1., 0., 0.]),
            "ffn_norm.weight"
            | "ffn_pre_exp_norm.weight"
            | "attn_norm.weight"
            | "output_norm.weight" => Ok(&[1.; STREAM_WIDTH]),
            _ => Err("unexpected vector"),
        }
    }
    #[test]
    fn branch_order_and_shortcut_are_both_observable() {
        let mut sparse = Vec::new();
        let mut dense = Vec::new();
        let mut routed = Vec::new();
        let out = target_hidden(
            &[1.; STREAM_WIDTH],
            vector,
            |id, is_sparse, x| {
                if is_sparse {
                    sparse.push(id);
                }
                assert_eq!(x[0].is_sign_positive(), id % 2 == 0);
                Ok(vec![if id % 2 == 0 { -1. } else { 1. }; STREAM_WIDTH])
            },
            |id, y, shortcut| {
                if let Some(x) = shortcut {
                    routed.push(id);
                    assert_eq!(x[0], -y[0]);
                } else {
                    dense.push(id);
                }
                Ok(vec![y[0].signum(); STREAM_WIDTH])
            },
            || "invalid",
        )
        .unwrap();
        assert_eq!(sparse, [3, 7, 12, 17, 22, 27, 32, 36]);
        assert_eq!(dense, [0, 1, 38, 39]);
        assert_eq!(routed.len(), 28);
        assert_eq!(
            (0..40)
                .filter(|i| !dense.contains(i) && !routed.contains(i))
                .collect::<Vec<_>>(),
            [2, 6, 11, 16, 21, 26, 31, 35]
        );
        assert_eq!(out, [1. / 1.00001f32.sqrt(); STREAM_WIDTH]);
    }
    #[test]
    fn bad_embedding_does_no_work_and_an_operator_error_stops_the_step() {
        for n in [1, STREAM_WIDTH] {
            let mut visits = Vec::new();
            let err = target_hidden(
                &vec![1.; n],
                vector,
                |id, _, _| {
                    visits.push(id);
                    Err("attention")
                },
                |_, _, _| panic!("unreachable"),
                || "invalid",
            )
            .unwrap_err();
            if n == 1 {
                assert!(visits.is_empty());
                assert_eq!(err, "invalid");
            } else {
                assert_eq!(visits, [0]);
                assert_eq!(err, "attention");
            }
        }
    }
    #[test]
    fn normalize_the_complete_weighted_row_before_expansion() {
        let a = [2.; LATENT];
        let b = [-1.; LATENT];
        let mut rows = [a.as_slice(); PICKS];
        rows[1] = &b;
        let mut weights = [0.; PICKS];
        weights[0] = 0.5;
        weights[1] = 0.25;
        let mut gain = [1.; LATENT];
        gain[1] = -2.;
        let result = routed_output(
            &weights,
            &rows,
            &gain,
            &[5.; STREAM_WIDTH],
            |x| {
                let expected = 0.75 * (0.5625f32 + 1e-5).sqrt().recip();
                assert_eq!(x[0], expected);
                assert_eq!(x[1], -2. * expected);
                Ok(vec![x[1]; STREAM_WIDTH])
            },
            || "invalid",
        )
        .unwrap();
        assert_eq!(
            result,
            [5. - 1.5 * (0.5625f32 + 1e-5).sqrt().recip(); STREAM_WIDTH]
        );
        for invalid in [f32::NAN, f32::INFINITY] {
            gain[0] = invalid;
            assert_eq!(
                routed_output(
                    &weights,
                    &rows,
                    &gain,
                    &[0.; STREAM_WIDTH],
                    |_| panic!(),
                    || "bad"
                ),
                Err("bad")
            );
        }
        gain[0] = 1.;
        for v in [vec![0.; STREAM_WIDTH - 1], vec![f32::NAN; STREAM_WIDTH]] {
            assert_eq!(
                routed_output(
                    &weights,
                    &rows,
                    &gain,
                    &[0.; STREAM_WIDTH],
                    |_| Ok(v),
                    || "bad"
                ),
                Err("bad")
            );
        }
        assert_eq!(
            routed_output(
                &weights,
                &rows,
                &gain,
                &[0.; STREAM_WIDTH],
                |_| Err("device"),
                || "bad"
            ),
            Err("device")
        );
    }
}
