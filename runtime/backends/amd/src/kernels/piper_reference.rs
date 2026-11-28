// =============================================================================
// File: piper_reference.rs
// Description: The CPU definitions the AMD VITS programs are held to bit for bit (TF-P02-082): each program's arithmetic in the CPU voice's order (`tenta-reference::vits`), with `exp`, `tanh`, `ln` and `erf` the contract's binary64 definitions (`tenta-numerics`), and the whole voice over a resident voice's weights in the same arithmetic.
// Example: let y = reference::conv(&x, rows, cols, &conv, 1.0, None, false);
// =============================================================================

//! **Independent of the programs, faithful to the CPU voice.** Every function here is the CPU
//! voice's loop (`tenta-reference::vits`, copied in its order) with its four transcendentals
//! replaced by the contract's: `exp(x) = f32(tenta_exp(f64(x)))`, `tanh(x) = f32(tenta_tanh(f64(x)))`,
//! `ln(y) = f32(ln_m(f64(y)))` for `y ≥ 1` (`tenta-numerics`' mantissa split), and the CPU voice's
//! own `erf` with `tenta_exp` for its `f64` exponential. Nothing else differs, so where the
//! platform's `libm` agrees with the contract in the last bit the two voices are the same voice.

// The definitions write each sum as the explicit loop over the indices the CPU voice names.
#![allow(clippy::needless_range_loop)]

use tenta_numerics::{
    LN2_HI_PART, LN2_LO_PART, SQRT_2, TENTA_LN_COEFFICIENTS, tenta_exp, tenta_tanh,
};
use tenta_tts::weights::{ConvWeights, PiperWeights};

/// `exp` as the programs compute it.
pub(crate) fn expf(x: f32) -> f32 {
    tenta_exp(f64::from(x)) as f32
}

/// `tanh` as the programs compute it.
pub(crate) fn tanhf(x: f32) -> f32 {
    tenta_tanh(f64::from(x)) as f32
}

/// `ln(y)` for `y ≥ 1` as the programs compute it: `tenta-numerics`' mantissa split, `+∞` itself.
pub(crate) fn lnf(y: f32) -> f32 {
    if y == f32::INFINITY {
        return y;
    }
    let u = f64::from(y);
    let bits = u.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let q = s * s;
    let p = TENTA_LN_COEFFICIENTS
        .iter()
        .rev()
        .fold(0.0_f64, |p, &c| p * q + c);
    let ln_m = (2.0 * s) * p;
    let e = exponent as f64;
    ((e * LN2_HI_PART) + ((e * LN2_LO_PART) + ln_m)) as f32
}

/// The CPU voice's `erf` (Numerical Recipes' Chebyshev fit of `erfc`) with `tenta_exp`.
pub(crate) fn erf(x: f32) -> f32 {
    let z = f64::from(x).abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let polynomial = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * tenta_exp(polynomial);
    let value = 1.0 - erfc;
    (if x >= 0.0 { value } else { -value }) as f32
}

pub(crate) fn gelu(v: f32) -> f32 {
    0.5 * v * (1.0 + erf(v / std::f32::consts::SQRT_2))
}

pub(crate) fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + expf(-v))
}

pub(crate) fn leaky(v: f32, slope: f32) -> f32 {
    if v >= 0.0 { v } else { v * slope }
}

/// A `[rows][cols]` matrix.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HostPlane {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl HostPlane {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub(crate) fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|v| f(*v)).collect(),
        }
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + b)
                .collect(),
        }
    }

    fn slice_rows(&self, from: usize, to: usize) -> Self {
        Self {
            rows: to - from,
            cols: self.cols,
            data: self.data[from * self.cols..to * self.cols].to_vec(),
        }
    }
}

/// The CPU voice's convolution: `same` pads by `(K − 1) / 2`.
pub(crate) fn conv(x: &HostPlane, node: &ConvWeights, same: bool) -> HostPlane {
    let [cout, cin_per_group, kernel] = node.dims;
    let pad = if same { (kernel - 1) / 2 } else { node.pad };
    let (dilation, groups) = (node.dilation, node.groups);
    let t_out = x.cols + 2 * pad - dilation * (kernel - 1);
    let mut out = HostPlane::zeros(cout, t_out);
    let per_out = cout / groups;
    for g in 0..groups {
        for o in 0..per_out {
            let co = g * per_out + o;
            for ci in 0..cin_per_group {
                let input = x.row(g * cin_per_group + ci);
                for k in 0..kernel {
                    let w = node.weight[(co * cin_per_group + ci) * kernel + k];
                    let shift = k * dilation;
                    let target = out.row_mut(co);
                    for (t, slot) in target.iter_mut().enumerate() {
                        let source = t + shift;
                        if source >= pad && source - pad < x.cols {
                            *slot += w * input[source - pad];
                        }
                    }
                }
            }
            if let Some(bias) = &node.bias {
                let b = bias[co];
                out.row_mut(co).iter_mut().for_each(|v| *v += b);
            }
        }
    }
    out
}

/// The CPU voice's transposed convolution.
pub(crate) fn conv_transpose(x: &HostPlane, node: &ConvWeights) -> HostPlane {
    let [cin, cout, kernel] = node.dims;
    let (stride, pad) = (node.stride, node.pad);
    let full = (x.cols - 1) * stride + kernel;
    let mut out = HostPlane::zeros(cout, full - 2 * pad);
    for ci in 0..cin {
        let input = x.row(ci);
        for co in 0..cout {
            for k in 0..kernel {
                let w = node.weight[(ci * cout + co) * kernel + k];
                let target = out.row_mut(co);
                for (t, value) in input.iter().enumerate() {
                    let at = t * stride + k;
                    if at >= pad && at - pad < target.len() {
                        target[at - pad] += w * value;
                    }
                }
            }
        }
    }
    if let Some(bias) = &node.bias {
        for co in 0..cout {
            let b = bias[co];
            out.row_mut(co).iter_mut().for_each(|v| *v += b);
        }
    }
    out
}

/// The CPU voice's LayerNorm over the channels.
pub(crate) fn layer_norm(x: &HostPlane, gamma: &[f32], beta: &[f32]) -> HostPlane {
    let mut out = HostPlane::zeros(x.rows, x.cols);
    for t in 0..x.cols {
        let mean = (0..x.rows).map(|c| x.data[c * x.cols + t]).sum::<f32>() / x.rows as f32;
        let var = (0..x.rows)
            .map(|c| (x.data[c * x.cols + t] - mean).powi(2))
            .sum::<f32>()
            / x.rows as f32;
        let inverse = 1.0 / (var + 1.0e-5).sqrt();
        for c in 0..x.rows {
            out.data[c * x.cols + t] =
                (x.data[c * x.cols + t] - mean) * inverse * gamma[c] + beta[c];
        }
    }
    out
}

/// The CPU voice's windowed relative attention of `heads` heads of `kc` channels over `t` tokens,
/// `emb_k`/`emb_v` `[2 window + 1][kc]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    q: &HostPlane,
    k: &HostPlane,
    v: &HostPlane,
    emb_k: &[f32],
    emb_v: &[f32],
    heads: usize,
    kc: usize,
    window: usize,
) -> HostPlane {
    let t = q.cols;
    let relative = |emb: &[f32]| -> Vec<f32> {
        let rows = 2 * window + 1;
        let pad = t.saturating_sub(window + 1);
        let start = (window + 1).saturating_sub(t);
        let mut padded = vec![0.0; (rows + 2 * pad) * kc];
        padded[pad * kc..(pad + rows) * kc].copy_from_slice(&emb[..rows * kc]);
        padded[start * kc..(start + 2 * t - 1) * kc].to_vec()
    };
    let (rk, rv) = (relative(emb_k), relative(emb_v));
    let scale = (kc as f32).sqrt().recip();
    let mut context = HostPlane::zeros(heads * kc, t);
    for head in 0..heads {
        for i in 0..t {
            let query: Vec<f32> = (0..kc)
                .map(|c| q.data[(head * kc + c) * t + i] * scale)
                .collect();
            let mut scores = vec![0.0_f32; t];
            for j in 0..t {
                let mut s = 0.0;
                for c in 0..kc {
                    s += query[c] * k.data[(head * kc + c) * t + j];
                }
                scores[j] = s;
            }
            for j in 0..t {
                let r = j + t - 1 - i;
                let mut s = 0.0;
                for c in 0..kc {
                    s += query[c] * rk[r * kc + c];
                }
                scores[j] += s;
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in &mut scores {
                *s = expf(*s - maximum);
                sum += *s;
            }
            scores.iter_mut().for_each(|s| *s /= sum);
            for c in 0..kc {
                let mut o = 0.0;
                for j in 0..t {
                    let r = j + t - 1 - i;
                    o += scores[j] * (v.data[(head * kc + c) * t + j] + rv[r * kc + c]);
                }
                context.data[(head * kc + c) * t + i] = o;
            }
        }
    }
    context
}

/// The CPU voice's inverse spline (bound 5, ten bins), the contract's `exp` and `ln`.
pub(crate) fn spline_inverse(input: f32, widths: &[f32], heights: &[f32], slopes: &[f32]) -> f32 {
    const BOUND: f32 = 5.0;
    const BINS: usize = 10;
    const MIN_WIDTH: f32 = 1.0e-3;
    const MIN_DERIVATIVE: f32 = 1.0e-3;
    if !(-BOUND..=BOUND).contains(&input) {
        return input;
    }
    let softmax = |values: &[f32]| -> Vec<f32> {
        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = values.iter().map(|v| expf(v - maximum)).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter()
            .map(|e| MIN_WIDTH + (1.0 - MIN_WIDTH * BINS as f32) * (e / sum))
            .collect()
    };
    let knots = |bins: &[f32]| -> Vec<f32> {
        let mut cumulative = [0.0_f32; BINS + 1];
        for i in 0..BINS {
            cumulative[i + 1] = cumulative[i] + bins[i];
        }
        let mut knots: Vec<f32> = cumulative.iter().map(|c| 2.0 * BOUND * c - BOUND).collect();
        knots[0] = -BOUND;
        knots[BINS] = BOUND;
        knots
    };
    let cum_widths = knots(&softmax(widths));
    let cum_heights = knots(&softmax(heights));
    let constant = super::piper::spline_boundary();
    let mut derivatives = [constant; BINS + 1];
    for (i, slope) in slopes.iter().enumerate() {
        derivatives[i + 1] = *slope;
    }
    let derivatives: Vec<f32> = derivatives
        .iter()
        .map(|v| MIN_DERIVATIVE + lnf(1.0 + expf(*v)))
        .collect();
    let mut searched = cum_heights.clone();
    searched[BINS] += 1.0e-6;
    let bin = searched
        .iter()
        .filter(|edge| **edge <= input)
        .count()
        .saturating_sub(1)
        .min(BINS - 1);
    let (cw, bw) = (cum_widths[bin], cum_widths[bin + 1] - cum_widths[bin]);
    let (ch, bh) = (cum_heights[bin], cum_heights[bin + 1] - cum_heights[bin]);
    let delta = bh / bw;
    let (d0, d1) = (derivatives[bin], derivatives[bin + 1]);
    let a = (input - ch) * (d0 + d1 - 2.0 * delta) + bh * (delta - d0);
    let b = bh * d0 - (input - ch) * (d0 + d1 - 2.0 * delta);
    let c = -delta * (input - ch);
    let discriminant = (b * b - 4.0 * a * c).max(0.0);
    let root = (2.0 * c) / (-b - discriminant.sqrt());
    root * bw + cw
}

/// The spline program over a `[1][t]` row and a `[29][t]` table, `scale` on the widths and heights.
pub(crate) fn spline(z: &[f32], h: &HostPlane, scale: f32) -> Vec<f32> {
    let t = z.len();
    (0..t)
        .map(|i| {
            let column = |c: usize| h.data[c * t + i];
            let widths: Vec<f32> = (0..10).map(|c| column(c) * scale).collect();
            let heights: Vec<f32> = (10..20).map(|c| column(c) * scale).collect();
            let slopes: Vec<f32> = (20..29).map(column).collect();
            spline_inverse(z[i], &widths, &heights, &slopes)
        })
        .collect()
}

// ---- the whole voice ------------------------------------------------------------------------------

fn tensor<'a>(weights: &'a PiperWeights, name: &str) -> &'a [f32] {
    weights.tensor(name).expect("the voice's tensor")
}

fn node<'a>(weights: &'a PiperWeights, scope: &str) -> &'a ConvWeights {
    weights.conv(scope).expect("the voice's convolution")
}

/// The text encoder: the hidden states and the prior's statistics.
pub(crate) fn encoder(weights: &PiperWeights, ids: &[u32]) -> (HostPlane, HostPlane) {
    let embedding = tensor(weights, "sid");
    let hidden = weights.dims["sid"][1];
    let kc = weights.dims["enc_p.encoder.attn_layers.0.emb_rel_k"][2];
    let window = (weights.dims["enc_p.encoder.attn_layers.0.emb_rel_k"][1] - 1) / 2;
    let t = ids.len();
    let mut x = HostPlane::zeros(hidden, t);
    for (i, id) in ids.iter().enumerate() {
        for c in 0..hidden {
            x.data[c * t + i] = embedding[*id as usize * hidden + c] * (hidden as f32).sqrt();
        }
    }
    for l in 0.. {
        let prefix = format!("/enc_p/encoder/attn_layers.{l}");
        if weights.conv(&format!("{prefix}/conv_q")).is_err() {
            break;
        }
        let q = conv(&x, node(weights, &format!("{prefix}/conv_q")), false);
        let k = conv(&x, node(weights, &format!("{prefix}/conv_k")), false);
        let v = conv(&x, node(weights, &format!("{prefix}/conv_v")), false);
        let context = attention(
            &q,
            &k,
            &v,
            tensor(weights, &format!("enc_p.encoder.attn_layers.{l}.emb_rel_k")),
            tensor(weights, &format!("enc_p.encoder.attn_layers.{l}.emb_rel_v")),
            hidden / kc,
            kc,
            window,
        );
        let y = conv(&context, node(weights, &format!("{prefix}/conv_o")), false);
        x = layer_norm(
            &x.add(&y),
            tensor(weights, &format!("enc_p.encoder.norm_layers_1.{l}.gamma")),
            tensor(weights, &format!("enc_p.encoder.norm_layers_1.{l}.beta")),
        );
        let f = format!("/enc_p/encoder/ffn_layers.{l}");
        let y = conv(&x, node(weights, &format!("{f}/conv_1")), true).map(|v| v.max(0.0));
        let y = conv(&y, node(weights, &format!("{f}/conv_2")), true);
        x = layer_norm(
            &x.add(&y),
            tensor(weights, &format!("enc_p.encoder.norm_layers_2.{l}.gamma")),
            tensor(weights, &format!("enc_p.encoder.norm_layers_2.{l}.beta")),
        );
    }
    let stats = conv(&x, node(weights, "/enc_p/proj"), false);
    (x, stats)
}

fn dds(weights: &PiperWeights, x: &HostPlane, prefix: &str, g: Option<&HostPlane>) -> HostPlane {
    let dotted = prefix.replace('/', ".");
    let dotted = dotted.trim_start_matches('.');
    let mut x = g.map_or_else(|| x.clone(), |g| x.add(g));
    for i in 0..3 {
        let y = conv(&x, node(weights, &format!("{prefix}/convs_sep.{i}")), false);
        let y = layer_norm(
            &y,
            tensor(weights, &format!("{dotted}.norms_1.{i}.gamma")),
            tensor(weights, &format!("{dotted}.norms_1.{i}.beta")),
        )
        .map(gelu);
        let y = conv(&y, node(weights, &format!("{prefix}/convs_1x1.{i}")), false);
        let y = layer_norm(
            &y,
            tensor(weights, &format!("{dotted}.norms_2.{i}.gamma")),
            tensor(weights, &format!("{dotted}.norms_2.{i}.beta")),
        )
        .map(gelu);
        x = x.add(&y);
    }
    x
}

/// The duration predictor backwards over the `2 t` scaled draws.
pub(crate) fn durations(weights: &PiperWeights, x: &HostPlane, scaled: &[f32]) -> Vec<f32> {
    let t = x.cols;
    let filters = node(weights, "/dp/flows.3/pre").dims[0];
    let h = conv(x, node(weights, "/dp/pre"), false);
    let h = dds(weights, &h, "/dp/convs", None);
    let h = conv(&h, node(weights, "/dp/proj"), false);
    let mut z = HostPlane {
        rows: 2,
        cols: t,
        data: scaled.to_vec(),
    };
    for (kind, index) in [
        ('c', 7),
        ('f', 6),
        ('c', 5),
        ('f', 4),
        ('c', 3),
        ('f', 2),
        ('a', 0),
    ] {
        match kind {
            'a' => {
                let m = tensor(weights, "dp.flows.0.m");
                let inverse = tensor(weights, "/dp/flows.0/Exp_output_0");
                for c in 0..2 {
                    for v in z.row_mut(c) {
                        *v = (*v - m[c]) * inverse[c];
                    }
                }
            }
            'f' => {
                let (a, b) = (z.row(0).to_vec(), z.row(1).to_vec());
                z.row_mut(0).copy_from_slice(&b);
                z.row_mut(1).copy_from_slice(&a);
            }
            _ => {
                let x0 = z.slice_rows(0, 1);
                let hh = conv(&x0, node(weights, &format!("/dp/flows.{index}/pre")), false);
                let hh = dds(weights, &hh, &format!("/dp/flows.{index}/convs"), Some(&h));
                let hh = conv(
                    &hh,
                    node(weights, &format!("/dp/flows.{index}/proj")),
                    false,
                );
                let moved = spline(z.row(1), &hh, (filters as f32).sqrt().recip());
                z.row_mut(1).copy_from_slice(&moved);
            }
        }
    }
    z.row(0).to_vec()
}

/// The prior over the frame index: `m + (d · exp(logs)) · noise_scale`.
pub(crate) fn expand(
    stats: &HostPlane,
    index: &[u32],
    draws: &[f32],
    noise_scale: f32,
) -> HostPlane {
    let channels = stats.rows / 2;
    let (t, frames) = (stats.cols, index.len());
    let mut zp = HostPlane::zeros(channels, frames);
    for c in 0..channels {
        for (f, token) in index.iter().enumerate() {
            let token = *token as usize;
            let mean = stats.data[c * t + token];
            let scale = expf(stats.data[(channels + c) * t + token]);
            zp.data[c * frames + f] = mean + draws[c * frames + f] * scale * noise_scale;
        }
    }
    zp
}

/// The coupling flow backwards.
pub(crate) fn flow_reverse(weights: &PiperWeights, z: &HostPlane) -> HostPlane {
    let channels = z.rows;
    let half = channels / 2;
    let mut z = z.clone();
    for i in (0..4).rev() {
        let mut flipped = HostPlane::zeros(channels, z.cols);
        for c in 0..channels {
            flipped.row_mut(c).copy_from_slice(z.row(channels - 1 - c));
        }
        let (x0, x1) = (
            flipped.slice_rows(0, half),
            flipped.slice_rows(half, channels),
        );
        let prefix = format!("/flow/flows.{}", 2 * i);
        let h = conv(&x0, node(weights, &format!("{prefix}/pre")), false);
        let width = h.rows;
        let mut skips = HostPlane::zeros(width, h.cols);
        let mut hidden = h;
        for layer in 0..4 {
            let input = conv(
                &hidden,
                node(weights, &format!("{prefix}/enc/in_layers.{layer}")),
                false,
            );
            let mut acts = HostPlane::zeros(width, input.cols);
            for c in 0..width {
                for t in 0..input.cols {
                    acts.data[c * input.cols + t] = tanhf(input.data[c * input.cols + t])
                        * sigmoid(input.data[(width + c) * input.cols + t]);
                }
            }
            let rs = conv(
                &acts,
                node(weights, &format!("{prefix}/enc/res_skip_layers.{layer}")),
                false,
            );
            if layer < 3 {
                hidden = hidden.add(&rs.slice_rows(0, width));
                skips = skips.add(&rs.slice_rows(width, 2 * width));
            } else {
                skips = skips.add(&rs);
            }
        }
        let mean = conv(&skips, node(weights, &format!("{prefix}/post")), false);
        let moved: Vec<f32> = x1.data.iter().zip(&mean.data).map(|(a, b)| a - b).collect();
        let mut next = HostPlane::zeros(channels, z.cols);
        next.data[..half * z.cols].copy_from_slice(&x0.data);
        next.data[half * z.cols..].copy_from_slice(&moved);
        z = next;
    }
    z
}

/// The HiFi-GAN vocoder.
pub(crate) fn decoder(weights: &PiperWeights, z: &HostPlane) -> Vec<f32> {
    let mut x = conv(z, node(weights, "/dec/conv_pre"), false);
    for i in 0..3 {
        x = x.map(|v| leaky(v, 0.1));
        x = conv_transpose(&x, node(weights, &format!("/dec/ups.{i}")));
        let mut sum: Option<HostPlane> = None;
        for j in 0..3 {
            let block = format!("/dec/resblocks.{}", i * 3 + j);
            let mut y = x.clone();
            for c in 0..2 {
                let t = y.map(|v| leaky(v, 0.1));
                let t = conv(&t, node(weights, &format!("{block}/convs.{c}")), false);
                y = t.add(&y);
            }
            sum = Some(sum.map_or_else(|| y.clone(), |s| s.add(&y)));
        }
        x = sum.map_or(x, |s| s.map(|v| v / 3.0));
    }
    x = x.map(|v| leaky(v, 0.01));
    let out = conv(&x, node(weights, "/dec/conv_post"), false);
    out.data.iter().map(|v| tanhf(*v)).collect()
}

/// **The whole voice in the programs' arithmetic**: `ids` with `scales = [noise, length, noise_w]`
/// and the draws of `seed` (`tenta_tts::noise`, the engine's streams), the durations clamped to
/// `max_frames_per_id`. Answers the samples.
pub(crate) fn synthesize(
    weights: &PiperWeights,
    ids: &[u32],
    scales: [f32; 3],
    seed: u64,
    max_frames_per_id: usize,
) -> Vec<f32> {
    let [noise_scale, length_scale, noise_w] = scales;
    let (x, stats) = encoder(weights, ids);
    let scaled: Vec<f32> = tenta_tts::noise::normals(seed, 0, 2 * ids.len())
        .iter()
        .map(|v| v * noise_w)
        .collect();
    let logw = durations(weights, &x, &scaled);
    let index = tenta_tts::plan::frame_tokens(&tenta_tts::plan::widths(
        &logw,
        length_scale,
        max_frames_per_id,
    ));
    let channels = stats.rows / 2;
    let draws = if noise_scale == 0.0 {
        vec![0.0; channels * index.len()]
    } else {
        tenta_tts::noise::normals(seed, 1, channels * index.len())
    };
    let zp = expand(&stats, &index, &draws, noise_scale);
    let z = flow_reverse(weights, &zp);
    decoder(weights, &z)
}
