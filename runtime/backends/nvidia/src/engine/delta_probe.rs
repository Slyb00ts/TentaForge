// =============================================================================
// File: delta_probe.rs
// Description: A precision probe for the prompt delta rule's group form (the FLA/WY design note of 2026-11-21): the real
//              inputs of one recurrent layer of the 27B captured from the engine after a prompt, then on the host the
//              serial f32 chain against the 16-token group form with its matrix operands rounded to BF16, TF32 or kept
//              f32 and the state stored f16 or f32. Diagnostic; ignored; prints a table. `delta_group_on_real_rows`
//              runs the matrix-unit kernel `delta_group_f32` over the same captured rows and holds its raw outputs and
//              state against its host form and the serial chain.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --lib delta_probe -- --ignored --nocapture
// =============================================================================

use super::*;

const GROUP: usize = 16;

fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

fn tf32(x: f32) -> f32 {
    let b = x.to_bits();
    let r = b.wrapping_add(0xfff + ((b >> 13) & 1)) & 0xffff_e000;
    f32::from_bits(r)
}

fn f16(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let a = x.abs();
    if a < 6.103_515_6e-5 {
        // subnormal: multiples of 2^-24
        let q = (f64::from(a) * f64::from(1u32 << 24)).round_ties_even() / f64::from(1u32 << 24);
        return (q as f32).copysign(x);
    }
    let b = x.to_bits();
    let r = f32::from_bits(b.wrapping_add(0xfff + ((b >> 13) & 1)) & 0xffff_e000);
    // `cvt.rn.f16.f32` overflows to infinity past the largest half
    if r.abs() > 65504.0 {
        f32::INFINITY.copysign(x)
    } else {
        r
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Operand {
    F32,
    Bf16,
    Tf32,
    F16,
}

impl Operand {
    fn r(self, x: f32) -> f32 {
        match self {
            Self::F32 => x,
            Self::Bf16 => bf16(x),
            Self::Tf32 => tf32(x),
            Self::F16 => f16(x),
        }
    }
}

/// One head's prepared inputs: `qn`, `kn`, `v` row-major `[token][width]`, `log_decay` and `beta` a token.
struct Head {
    qn: Vec<f32>,
    kn: Vec<f32>,
    v: Vec<f32>,
    log_decay: Vec<f32>,
    beta: Vec<f32>,
}

/// The serial chain (the decode kernel's order); `store` rounds the state after every token.
fn serial(h: &Head, w: usize, store: fn(f32) -> f32) -> (Vec<f32>, Vec<f32>) {
    let n = h.beta.len();
    let mut s = vec![0f32; w * w];
    let mut out = vec![0f32; n * w];
    let mut read = vec![0f32; w];
    for t in 0..n {
        let decay = h.log_decay[t].exp();
        let (q, k, v) = (&h.qn[t * w..][..w], &h.kn[t * w..][..w], &h.v[t * w..][..w]);
        read.iter_mut().for_each(|r| *r = 0.0);
        for i in 0..w {
            for j in 0..w {
                s[i * w + j] *= decay;
                read[j] += s[i * w + j] * k[i];
            }
        }
        let corr: Vec<f32> = (0..w).map(|j| h.beta[t] * (v[j] - read[j])).collect();
        let o = &mut out[t * w..][..w];
        for i in 0..w {
            for j in 0..w {
                // the kernel adds the output before it rounds the state to its stored format
                let next = s[i * w + j] + k[i] * corr[j];
                o[j] += next * q[i];
                s[i * w + j] = store(next);
            }
        }
    }
    (out, s)
}

/// The group form: every product's operands rounded by `op`, f32 accumulation, the state stored by `store` at every
/// group boundary.
fn grouped(h: &Head, w: usize, op: Operand, store: fn(f32) -> f32) -> (Vec<f32>, Vec<f32>, f32) {
    let n = h.beta.len();
    // the largest magnitude any product operand takes (`U-hat`, `W`, `U`, the state), to see the f16 range kept
    let mut largest = 0f32;
    let mut s = vec![0f32; w * w]; // [key i][value j]
    let mut out = vec![0f32; n * w];
    let r = |x: f32| op.r(x);
    for g0 in (0..n).step_by(GROUP) {
        let len = GROUP.min(n - g0);
        // cumulative log decay inside the group, own token included
        let cum: Vec<f32> = h.log_decay[g0..g0 + len]
            .iter()
            .scan(0f32, |acc, x| {
                *acc += x;
                Some(*acc)
            })
            .collect();
        let k = |t: usize| &h.kn[(g0 + t) * w..][..w];
        let q = |t: usize| &h.qn[(g0 + t) * w..][..w];
        let v = |t: usize| &h.v[(g0 + t) * w..][..w];
        let dot = |a: &[f32], b: &[f32]| -> f32 {
            let mut x = 0f32;
            for i in 0..w {
                x += r(a[i]) * r(b[i]);
            }
            x
        };
        // A[t][s] = beta_t exp(cum_t - cum_s) k_t.k_s, s < t; T = (I + A)^-1 by forward substitution (f32)
        let mut a = vec![0f32; len * len];
        for t in 0..len {
            for u in 0..t {
                a[t * len + u] = h.beta[g0 + t] * (cum[t] - cum[u]).exp() * dot(k(t), k(u));
            }
        }
        // rhs rows: beta_t v_t (for U-hat) and beta_t exp(cum_t) k_t (for W); solve (I + A) X = rhs
        let mut uhat = vec![0f32; len * w];
        let mut wm = vec![0f32; len * w];
        for t in 0..len {
            let (bt, et) = (h.beta[g0 + t], cum[t].exp());
            for j in 0..w {
                let mut x = bt * v(t)[j];
                let mut y = bt * et * k(t)[j];
                for u in 0..t {
                    x -= r(a[t * len + u]) * r(uhat[u * w + j]);
                    y -= r(a[t * len + u]) * r(wm[u * w + j]);
                }
                uhat[t * w + j] = x;
                wm[t * w + j] = y;
            }
        }
        largest = uhat
            .iter()
            .chain(&wm)
            .chain(&s)
            .fold(largest, |m, x| m.max(x.abs()));
        // U = U-hat - W S0
        let mut u_rows = vec![0f32; len * w];
        for t in 0..len {
            for j in 0..w {
                let mut x = 0f32;
                for i in 0..w {
                    x += r(wm[t * w + i]) * r(s[i * w + j]);
                }
                u_rows[t * w + j] = uhat[t * w + j] - x;
            }
        }
        largest = u_rows.iter().fold(largest, |m, x| m.max(x.abs()));
        // o_t = exp(cum_t) S0^T q_t + sum_{u<=t} exp(cum_t - cum_u) (q_t.k_u) U_u
        for t in 0..len {
            let et = cum[t].exp();
            let coeff: Vec<f32> = (0..=t)
                .map(|u| (cum[t] - cum[u]).exp() * dot(q(t), k(u)))
                .collect();
            for j in 0..w {
                let mut x = 0f32;
                for i in 0..w {
                    x += r(et * q(t)[i]) * r(s[i * w + j]);
                }
                let mut y = 0f32;
                for (u, c) in coeff.iter().enumerate() {
                    y += r(*c) * r(u_rows[u * w + j]);
                }
                out[(g0 + t) * w + j] = x + y;
            }
        }
        // S <- exp(cum_G) S + sum_u exp(cum_G - cum_u) k_u U_u^T
        let eg = cum[len - 1].exp();
        let tail: Vec<f32> = (0..len).map(|u| (cum[len - 1] - cum[u]).exp()).collect();
        for i in 0..w {
            for j in 0..w {
                let mut x = 0f32;
                for u in 0..len {
                    x += r(tail[u] * k(u)[i]) * r(u_rows[u * w + j]);
                }
                s[i * w + j] = store(eg * s[i * w + j] + x);
            }
        }
    }
    (out, s, largest)
}

/// Relative L2 errors of each token's output against the reference: mean, 99th percentile, max, and the mean over the
/// last quarter of the tokens.
fn errors(reference: &[f32], got: &[f32], w: usize) -> [f64; 4] {
    let n = reference.len() / w;
    let mut e: Vec<f64> = (0..n)
        .map(|t| {
            let (a, b) = (&reference[t * w..][..w], &got[t * w..][..w]);
            let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
            let den: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum();
            (num / den.max(1e-30)).sqrt()
        })
        .collect();
    let tail: f64 = e[n * 3 / 4..].iter().sum::<f64>() / (n - n * 3 / 4) as f64;
    let mean = e.iter().sum::<f64>() / n as f64;
    e.sort_by(f64::total_cmp);
    [mean, e[n * 99 / 100], e[n - 1], tail]
}

fn read_f32s(buffer: &DeviceBuffer, floats: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; floats * 4];
    buffer
        .view(0, floats * 4)
        .expect("a view")
        .read(&mut bytes)
        .expect("a read");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// One recurrent layer's delta-rule inputs, read off the card after every prompt pass: `conv` (`[token][ch]`), `alpha`
/// and `beta` (`[token][coef]`), the layer's `a` and `dt_bias` (a value head).
struct Captured {
    conv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    w: usize,
    kh: usize,
    vh: usize,
    ch: usize,
    coef: usize,
    eps: f32,
}

/// Runs the engine over the model's first `layer + 1` layers for `ids` (prompt passes of 1,024 rows) and captures
/// layer `layer`'s delta-rule inputs. The fused prompt kernel leaves them untouched; the split kernels' prepare (sm_86
/// and sm_89) rewrites `conv_out`, `alpha` and `beta` in place, so on those targets the engine runs the fused kernel
/// built for the card instead: **the layers before the probed one then run fused there, not Split.** Both are held bit
/// for bit to the one-token kernel on the card's own architecture up to 256 tokens a seat (`tests/delta_rule_identity.rs`),
/// so the rows are expected to be Split's; over the capture's passes of 1,024 rows that is unchecked, which a precision
/// probe that needs realistic rows does not depend on.
fn capture(card: &Arc<Card>, path: &std::path::Path, ids: &[u32], layer: usize) -> Captured {
    let pass = 1024usize;
    let max_blocks = ids.len().div_ceil(16) + 32;
    let limits = EngineLimits {
        seats: 1,
        pool_blocks: max_blocks,
        max_blocks,
        max_rows: pass,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut file = crate::loader::GgufFile::open(path).expect("the model file");
    let mut engine =
        Engine::from_gguf(card, &mut file, limits, Some(layer + 1)).expect("the engine");
    let target = target_of(card).expect("the target");
    if target != Target::Sm121a {
        let fused = load_kernel(
            card,
            e(recurrence::delta_rule_chunk_f32_in(
                target,
                engine.shape.width,
                engine.state_format,
                recurrence::OutputGate::Silu,
            ))
            .expect("the fused kernel"),
            &mut engine.kernels._modules,
        )
        .expect("loaded");
        engine.kernels.delta_chunk = Some(DeltaChunk::Fused(fused));
    }
    let row: Vec<u32> = (0..max_blocks as u32).collect();
    engine.set_table_row(0, &row).expect("a table row");
    let shape = engine.shape;
    let (w, kh, vh) = (
        shape.width as usize,
        shape.key_heads as usize,
        shape.value_heads as usize,
    );
    let ch = channels(&shape) as usize;
    let coef = coefficient_rows(&shape) as usize;
    let Mixer::Delta { a, dt_bias, .. } = &engine.layers[layer].mixer else {
        panic!("layer {layer} is not recurrent");
    };
    let (a, dt_bias) = (read_f32s(a, vh), read_f32s(dt_bias, vh));
    let (mut conv, mut alpha, mut beta) = (Vec::new(), Vec::new(), Vec::new());
    for first in (0..ids.len()).step_by(pass) {
        let count = pass.min(ids.len() - first);
        let rows: Vec<StepRow> = (0..count)
            .map(|i| StepRow {
                slot: 0,
                token: ids[first + i],
                position: (first + i) as u32,
            })
            .collect();
        engine.step(&rows, count).expect("a prompt pass");
        conv.extend(read_f32s(&engine.buffers.conv_out, count * ch));
        alpha.extend(read_f32s(&engine.buffers.alpha, count * coef));
        beta.extend(read_f32s(&engine.buffers.beta, count * coef));
    }
    Captured {
        conv,
        alpha,
        beta,
        a,
        dt_bias,
        w,
        kh,
        vh,
        ch,
        coef,
        eps: shape.eps,
    }
}

/// The probe's heads of a capture: the L2 norms, the gates in `f64`, every head's prepared rows.
fn heads_of(c: &Captured) -> Vec<Head> {
    let Captured {
        conv,
        alpha,
        beta,
        a,
        dt_bias,
        w,
        kh,
        vh,
        ch,
        coef,
        eps,
    } = c;
    let (w, kh, vh, ch, coef, eps) = (*w, *kh, *vh, *ch, *coef, *eps);
    let n = alpha.len() / coef;
    let scale = 1.0 / (w as f32).sqrt();
    let norm_of = |x: &[f32]| 1.0 / x.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    (0..vh)
        .map(|h| {
            let kq = h % kh;
            let mut head = Head {
                qn: Vec::with_capacity(n * w),
                kn: Vec::with_capacity(n * w),
                v: Vec::with_capacity(n * w),
                log_decay: Vec::with_capacity(n),
                beta: Vec::with_capacity(n),
            };
            for t in 0..n {
                let row = &conv[t * ch..][..ch];
                let q = &row[kq * w..][..w];
                let k = &row[kh * w + kq * w..][..w];
                let v = &row[2 * kh * w + h * w..][..w];
                let (iq, ik) = (norm_of(q), norm_of(k));
                head.qn.extend(q.iter().map(|x| (x * iq) * scale));
                head.kn.extend(k.iter().map(|x| x * ik));
                head.v.extend_from_slice(v);
                let x = f64::from(alpha[t * coef + h] + dt_bias[h]);
                let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
                head.log_decay.push((softplus * f64::from(a[h])) as f32);
                head.beta
                    .push((1.0 / (1.0 + f64::from(-beta[t * coef + h]).exp())) as f32);
            }
            head
        })
        .collect()
}

/// The model file and the token ids of the probes (`TENTA_NVIDIA_TP_MODEL`, `TENTA_PROBE_IDS`).
fn probe_inputs() -> (std::path::PathBuf, Vec<u32>) {
    let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
        || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
        std::path::PathBuf::from,
    );
    let ids: Vec<u32> =
        std::fs::read_to_string(std::env::var("TENTA_PROBE_IDS").expect("TENTA_PROBE_IDS"))
            .expect("the ids")
            .trim()
            .split(',')
            .map(|t| t.parse().expect("an id"))
            .collect();
    (path, ids)
}

/// **The group form's precision on real rows.** Captures layer `layer`'s delta-rule inputs (the engine run over its
/// first `layer + 1` layers, prompt passes of 1,024 rows) for the token ids in `TENTA_PROBE_IDS` (a comma-separated
/// file), then prints each variant's relative output error against the serial f32 chain, a head and token at a time.
/// On sm_86 and sm_89 the layers before the probed one run the fused prompt kernel, not Split ([`capture`]).
#[test]
#[ignore = "a GPU process: opens card 0 and reads the Qwen 3.8 27B file"]
fn delta_probe() {
    let (path, ids) = probe_inputs();
    let layers: Vec<usize> = std::env::var("TENTA_PROBE_LAYERS")
        .unwrap_or_else(|_| "2".into())
        .split(',')
        .map(|t| t.parse().expect("a layer"))
        .collect();
    let card = crate::driver::Driver::load()
        .expect("the driver")
        .open(0)
        .expect("a card");
    for layer in layers {
        let captured = capture(&card, &path, &ids, layer);
        let (w, ch, vh, n) = (captured.w, captured.ch, captured.vh, ids.len());
        let raw_q_norm: f32 = (0..n.min(64))
            .map(|t| {
                let q = &captured.conv[t * ch..][..w];
                q.iter().map(|v| v * v).sum::<f32>().sqrt()
            })
            .sum::<f32>()
            / n.min(64) as f32;
        let heads = heads_of(&captured);
        drop(captured);
        let keep = |x: f32| x;
        type Variant = (&'static str, Option<Operand>, fn(f32) -> f32);
        let variants: [Variant; 8] = [
            ("serial, state f16 every token (today's default)", None, f16),
            ("group, f32 operands, state f32", Some(Operand::F32), keep),
            (
                "group, f32 operands, state f16 at boundaries",
                Some(Operand::F32),
                f16,
            ),
            ("group, TF32 operands, state f32", Some(Operand::Tf32), keep),
            (
                "group, TF32 operands, state f16 at boundaries",
                Some(Operand::Tf32),
                f16,
            ),
            (
                "group, f16 operands, state f16 at boundaries",
                Some(Operand::F16),
                f16,
            ),
            ("group, BF16 operands, state f32", Some(Operand::Bf16), keep),
            (
                "group, BF16 operands, state f16 at boundaries",
                Some(Operand::Bf16),
                f16,
            ),
        ];
        let results: Vec<(Vec<[f64; 5]>, f64)> = std::thread::scope(|scope| {
            let jobs: Vec<_> = heads
                .iter()
                .map(|head| {
                    scope.spawn(move || {
                        let (reference, s_ref) = serial(head, w, keep);
                        let s_norm: f64 = s_ref
                            .iter()
                            .map(|x| f64::from(*x).powi(2))
                            .sum::<f64>()
                            .sqrt();
                        let per: Vec<[f64; 5]> = variants
                            .iter()
                            .map(|(_, op, store)| {
                                let (got, s, largest) = match op {
                                    None => {
                                        let (got, s) = serial(head, w, *store);
                                        (got, s, 0.0)
                                    }
                                    Some(op) => grouped(head, w, *op, *store),
                                };
                                let se: f64 = s
                                    .iter()
                                    .zip(&s_ref)
                                    .map(|(x, y)| f64::from(x - y).powi(2))
                                    .sum::<f64>()
                                    .sqrt()
                                    / s_norm.max(1e-30);
                                let e = errors(&reference, &got, w);
                                [e[0], e[1], e[2], se, f64::from(largest)]
                            })
                            .collect();
                        (per, s_norm)
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|j| j.join().expect("a head"))
                .collect()
        });
        println!(
            "layer {layer}: {n} tokens, {vh} value heads of {w}; raw |q| mean over the first rows {raw_q_norm:.3} (1.0 would mean the capture read normalised rows)"
        );
        println!(
            "| variant | mean rel. error | p99 (worst head) | max | final state rel. error (worst head) | largest operand |"
        );
        println!("|---|---|---|---|---|---|");
        for (i, (name, _, _)) in variants.iter().enumerate() {
            let mean = results.iter().map(|(p, _)| p[i][0]).sum::<f64>() / results.len() as f64;
            let p99 = results.iter().map(|(p, _)| p[i][1]).fold(0.0, f64::max);
            let max = results.iter().map(|(p, _)| p[i][2]).fold(0.0, f64::max);
            let state = results.iter().map(|(p, _)| p[i][3]).fold(0.0, f64::max);
            let largest = results.iter().map(|(p, _)| p[i][4]).fold(0.0, f64::max);
            println!(
                "| {name} | {mean:.2e} | {p99:.2e} | {max:.2e} | {state:.2e} | {largest:.3e} |"
            );
        }
    }
}

/// **`delta_group_f32` on real rows** (step 1 of the design note's order of work): layer `TENTA_PROBE_LAYERS` (its
/// first entry, 30 by default) of the 27B captured for the token ids in `TENTA_PROBE_IDS`, the kernel run over the
/// whole prompt in one launch from a zero state (one seat, every value head), on both roads (an f16 state with f16
/// operands, an `f32` state with TF32 operands), and its raw outputs and final state set against its host form
/// (`delta_group_reference`, the same algorithm and roundings), the serial `f32` chain, and the probe's own rows
/// (today's default, the probe's group form with the road's operands and state). The kernel is built for the
/// card's own target; on sm_86 and sm_89 the layers before the probed one run the fused prompt kernel, not Split
/// ([`capture`]).
#[test]
#[ignore = "a GPU process: opens card 0 and reads the Qwen 3.8 27B file"]
fn delta_group_on_real_rows() {
    use crate::emitter::kernels::attention::f16_bits_to_f32;
    use crate::emitter::kernels::delta_group::{
        DeltaGroupOutput, delta_group_f32, delta_group_launch_config, delta_group_prepare,
        delta_group_reference,
    };
    let (path, ids) = probe_inputs();
    let layer: usize = std::env::var("TENTA_PROBE_LAYERS")
        .unwrap_or_else(|_| "30".into())
        .split(',')
        .next()
        .expect("a layer")
        .parse()
        .expect("a layer");
    let card = crate::driver::Driver::load()
        .expect("the driver")
        .open(0)
        .expect("a card");
    let c = capture(&card, &path, &ids, layer);
    let (n, w, kh, vh, ch, coef) = (ids.len(), c.w, c.kh, c.vh, c.ch, c.coef);
    let scale = 1.0 / (w as f32).sqrt();
    for format in [recurrence::StateFormat::F16, recurrence::StateFormat::F32] {
        let state_bytes = format.bytes() as usize;
        let (operand, stored): (Operand, fn(f32) -> f32) = match format {
            recurrence::StateFormat::F16 => (Operand::F16, f16),
            _ => (Operand::Tf32, |x| x),
        };
        // ---- the kernel, one launch over the whole prompt ----
        let kernel = delta_group_f32(
            target_of(&card).expect("the target"),
            w as u32,
            format,
            DeltaGroupOutput::Raw,
            recurrence::OutputGate::Silu,
            recurrence::PageStride::Packed,
        )
        .expect("built");
        let module = card.load_ptx(kernel.image.text()).expect("loaded");
        let function = module
            .function(&kernel.descriptor.name)
            .expect("the function");
        let put = |bytes: Vec<u8>| {
            let buffer = card.alloc(bytes.len().max(16)).expect("an allocation");
            buffer.write(&bytes).expect("a write");
            buffer
        };
        let f32_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let bufs = [
            put(f32_bytes(&c.conv)),
            put(vec![0u8; n * vh * w * 4]),
            put(f32_bytes(&c.alpha)),
            put(f32_bytes(&c.beta)),
            put(f32_bytes(&c.dt_bias)),
            put(f32_bytes(&c.a)),
            put(f32_bytes(&vec![1.0f32; w])),
            put(vec![0u8; vh * w * w * state_bytes]),
            put(0u32.to_le_bytes().to_vec()),
        ];
        let out = card.alloc(n * vh * w * 4).expect("the output");
        let config = delta_group_launch_config(format, 1, vh as u32, 1, DeltaGroupOutput::Raw)
            .expect("a launch");
        function
            .launch(
                config.grid,
                config.block,
                config.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&bufs[0]),
                    Arg::Ptr(&bufs[1]),
                    Arg::Ptr(&bufs[2]),
                    Arg::Ptr(&bufs[3]),
                    Arg::Ptr(&bufs[4]),
                    Arg::Ptr(&bufs[5]),
                    Arg::Ptr(&bufs[6]),
                    Arg::Ptr(&bufs[7]),
                    Arg::Ptr(&bufs[8]),
                    Arg::Ptr(&out),
                    Arg::U32(vh as u32),
                    Arg::U32(kh as u32),
                    Arg::U32(1),
                    Arg::U32(n as u32),
                    Arg::U32(coef as u32),
                    Arg::U32(c.eps.to_bits()),
                    Arg::U32(scale.to_bits()),
                ],
                None,
            )
            .expect("the launch");
        card.synchronize().expect("the card");
        let got = read_f32s(&out, n * vh * w);
        let mut raw_state = vec![0u8; vh * w * w * state_bytes];
        bufs[7]
            .view(0, raw_state.len())
            .expect("a view")
            .read(&mut raw_state)
            .expect("a read");
        let got_state: Vec<f32> = if format == recurrence::StateFormat::F16 {
            raw_state
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_bits_to_f32(u16::from_le_bytes(*b)))
                .collect()
        } else {
            raw_state
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        assert!(got.iter().all(|x| x.is_finite()), "a row with no number");
        // ---- the host rows, a head a thread ----
        let probe_heads = heads_of(&c);
        let keep = |x: f32| x;
        let relative = |reference: &[f32], other: &[f32]| -> f64 {
            let num: f64 = reference
                .iter()
                .zip(other)
                .map(|(x, y)| f64::from(x - y).powi(2))
                .sum();
            let den: f64 = reference.iter().map(|x| f64::from(*x).powi(2)).sum();
            (num / den.max(1e-30)).sqrt()
        };
        // per head: [kernel vs host, kernel vs serial, host vs serial, probe group f16 vs serial, today's default vs
        // serial] as [mean, p99, max, state]
        let per_head: Vec<[[f64; 4]; 5]> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..vh)
                .map(|h| {
                    let (c, got, got_state, probe) = (&c, &got, &got_state, &probe_heads[h]);
                    scope.spawn(move || {
                        let kq = h % kh;
                        let pick = |off: usize| -> Vec<f32> {
                            (0..n)
                                .flat_map(|t| c.conv[t * ch + off..][..w].to_vec())
                                .collect()
                        };
                        let coefs =
                            |v: &[f32]| -> Vec<f32> { (0..n).map(|t| v[t * coef + h]).collect() };
                        let head = delta_group_prepare(
                            &pick(kq * w),
                            &pick((kh + kq) * w),
                            &pick((2 * kh + h) * w),
                            &coefs(&c.alpha),
                            &coefs(&c.beta),
                            c.dt_bias[h],
                            c.a[h],
                            c.eps,
                            scale,
                        );
                        let mut host_state = vec![0f32; w * w];
                        let host = delta_group_reference(&head, &mut host_state, format);
                        let (chain, chain_state) = serial(probe, w, keep);
                        let (probe_group, probe_state, _) = grouped(probe, w, operand, stored);
                        let (today, today_state) = serial(probe, w, f16);
                        let kernel_rows: Vec<f32> = (0..n)
                            .flat_map(|t| got[(t * vh + h) * w..][..w].to_vec())
                            .collect();
                        let kernel_state = &got_state[h * w * w..][..w * w];
                        let row = |reference: &[f32], other: &[f32], s_ref: &[f32], s: &[f32]| {
                            let e = errors(reference, other, w);
                            [e[0], e[1], e[2], relative(s_ref, s)]
                        };
                        [
                            row(&host, &kernel_rows, &host_state, kernel_state),
                            row(&chain, &kernel_rows, &chain_state, kernel_state),
                            row(&chain, &host, &chain_state, &host_state),
                            row(&chain, &probe_group, &chain_state, &probe_state),
                            row(&chain, &today, &chain_state, &today_state),
                        ]
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|j| j.join().expect("a head"))
                .collect()
        });
        println!(
            "layer {layer}: {n} tokens, {vh} value heads of {w}, one launch of delta_group_f32 from a zero state, {format:?} state"
        );
        println!(
            "| rows | mean rel. error | p99 (worst head) | max | final state rel. error (worst head) |"
        );
        println!("|---|---|---|---|---|");
        for (i, name) in [
            "kernel against its host form",
            "kernel against the serial f32 chain",
            "host form against the serial f32 chain",
            "probe's group form (the road's operands and state) against the serial f32 chain",
            "today's default (serial, f16 state every token) against the serial f32 chain",
        ]
        .iter()
        .enumerate()
        {
            let mean = per_head.iter().map(|p| p[i][0]).sum::<f64>() / vh as f64;
            let p99 = per_head.iter().map(|p| p[i][1]).fold(0.0, f64::max);
            let max = per_head.iter().map(|p| p[i][2]).fold(0.0, f64::max);
            let state = per_head.iter().map(|p| p[i][3]).fold(0.0, f64::max);
            println!("| {name} | {mean:.2e} | {p99:.2e} | {max:.2e} | {state:.2e} |");
        }
        // the kernel holds the recurrence, not only its own host form: under today's default against the serial chain,
        // and near the probe's figure (about 4e-4 on layers 2, 30, 62)
        let mean_of = |i: usize| per_head.iter().map(|p| p[i][0]).sum::<f64>() / vh as f64;
        assert!(mean_of(0) < 5e-4, "the kernel is not its host form");
        assert!(
            mean_of(1) < 1e-3 && mean_of(1) < mean_of(4),
            "the kernel is farther from the recurrence than today's default"
        );
    }
}
