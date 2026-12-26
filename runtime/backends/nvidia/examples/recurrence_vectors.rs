// =============================================================================
// File: recurrence_vectors.rs
// Description: Cases for `conv_silu_f32` (mode `conv`) and `delta_rule_f32` (mode `delta`) for `run_cases.c`: rows are
//              decode tokens of different seats (their window / state found through `slots`, scattered among
//              spare slots), run whole, alone, in subsets, reversed and permuted; the state and window are
//              compared after the step too. Example shapes: 4 key heads, 8 value heads, width 128, 4 taps.
// Example: cargo run -p tenta-backend-nvidia --example recurrence_vectors -- conv|delta <out-dir> [width]
// =============================================================================

#[path = "common/cases.rs"]
mod cases;

use cases::{Cases, u32s, words};
use tenta_backend_nvidia::{
    emitter::kernels::recurrence::{
        OutputGate, PageStride, conv_launch_config, conv_silu_f32, conv_silu_reference,
        delta_launch_config, delta_rule_f32, delta_rule_reference,
    },
    kernel::Target,
};

const KH: usize = 4;
const VH: usize = 8;
const TAPS: usize = 4;
const M: usize = 16;
const SLOTS: usize = 24;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

fn orders() -> [(&'static str, Vec<usize>); 6] {
    [
        ("m16", (0..M).collect()),
        ("m1", vec![5]),
        ("m8", (4..12).collect()),
        ("m16_reversed", (0..M).rev().collect()),
        ("m5_mixed", vec![15, 0, 9, 3, 12]),
        ("m16_permuted", (0..M).map(|i| (i * 7 + 3) % M).collect()),
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let delta = args[1] == "delta";
    let width: usize = args.get(3).map_or(128, |s| s.parse().unwrap());
    let channels = 2 * KH * width + VH * width;
    let inner = VH * width;
    let mut rng = Rng(0x5eed_0000_1234_abcd);
    // seat slots of the rows: distinct, scattered
    let mut ids: Vec<u32> = (0..SLOTS as u32).collect();
    for i in (1..ids.len()).rev() {
        ids.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    let slots: Vec<u32> = ids[..M].to_vec();
    if !delta {
        let kernel = conv_silu_f32(Target::Sm121a, PageStride::Packed).unwrap();
        let mut c = Cases::new(&args[2], &kernel.descriptor.name, kernel.image.text());
        let mixed: Vec<f32> = (0..M * channels).map(|_| rng.unit(3.0)).collect();
        let weights: Vec<f32> = (0..channels * TAPS).map(|_| rng.unit(1.0)).collect();
        let window: Vec<f32> = (0..SLOTS * TAPS * channels)
            .map(|_| rng.unit(3.0))
            .collect();
        let mut after = window.clone();
        let mut expected = vec![0f32; M * channels];
        for r in 0..M {
            for ch in 0..channels {
                let mut w: Vec<f32> = (0..TAPS)
                    .map(|t| window[(slots[r] as usize * TAPS + t) * channels + ch])
                    .collect();
                expected[r * channels + ch] = conv_silu_reference(
                    &mut w,
                    mixed[r * channels + ch],
                    &weights[ch * TAPS..(ch + 1) * TAPS],
                );
                for t in 0..TAPS {
                    after[(slots[r] as usize * TAPS + t) * channels + ch] = w[t];
                }
            }
        }
        for (label, used) in orders() {
            let mut exp_window = window.clone();
            for &r in &used {
                for t in 0..TAPS {
                    for ch in 0..channels {
                        let at = (slots[r] as usize * TAPS + t) * channels + ch;
                        exp_window[at] = after[at];
                    }
                }
            }
            let rows = |v: &[f32], w: usize| {
                used.iter()
                    .flat_map(|&r| v[r * w..(r + 1) * w].to_vec())
                    .collect::<Vec<f32>>()
            };
            let g = conv_launch_config(used.len() as u32, channels as u32).unwrap();
            c.begin(label, g.grid, g.block, 0);
            c.input(&words(&rows(&mixed, channels)));
            c.in_out(&words(&window), &words(&exp_window));
            c.input(&u32s(&used.iter().map(|&r| slots[r]).collect::<Vec<_>>()));
            c.input(&words(&weights));
            c.output(&words(&rows(&expected, channels)));
            c.u32(TAPS as u32);
            c.u32(channels as u32);
            c.u32(used.len() as u32);
            c.u32(1);
            c.end();
        }
        // Prefill: S seats with T consecutive tokens each (rows `seat * T + t`), whole and as two chunks.
        let (seats_n, steps_n) = (4usize, 6usize);
        let mixed2: Vec<f32> = (0..seats_n * steps_n * channels)
            .map(|_| rng.unit(3.0))
            .collect();
        let advance = |win: &[f32], from: usize, to: usize| {
            let mut win = win.to_vec();
            let mut out = Vec::new();
            for seat in 0..seats_n {
                for t in from..to {
                    for ch in 0..channels {
                        let mut w: Vec<f32> = (0..TAPS)
                            .map(|tap| win[(slots[seat] as usize * TAPS + tap) * channels + ch])
                            .collect();
                        let y = conv_silu_reference(
                            &mut w,
                            mixed2[(seat * steps_n + t) * channels + ch],
                            &weights[ch * TAPS..(ch + 1) * TAPS],
                        );
                        for tap in 0..TAPS {
                            win[(slots[seat] as usize * TAPS + tap) * channels + ch] = w[tap];
                        }
                        out.push((seat, t, ch, y));
                    }
                }
            }
            (out, win)
        };
        let gather = |from: usize, to: usize| -> Vec<f32> {
            (0..seats_n)
                .flat_map(|seat| {
                    (from..to).flat_map(move |t| (0..channels).map(move |ch| (seat, t, ch)))
                })
                .map(|(seat, t, ch)| mixed2[(seat * steps_n + t) * channels + ch])
                .collect()
        };
        let mut chain = window.clone();
        for (label, from, to) in [
            ("prefill_whole_t6", 0usize, 6usize),
            ("prefill_chunk1_t2", 0, 2),
            ("prefill_chunk2_t4", 2, 6),
        ] {
            let init = if label == "prefill_chunk2_t4" {
                chain.clone()
            } else {
                window.clone()
            };
            let (out, after) = advance(&init, from, to);
            if label == "prefill_chunk1_t2" {
                chain = after.clone();
            }
            let expected_out: Vec<f32> = out.iter().map(|o| o.3).collect();
            let g = conv_launch_config((seats_n * (to - from)) as u32, channels as u32).unwrap();
            let _ = g;
            // grid over (seat, channel) pairs: one thread each
            let threads = (seats_n * channels) as u32;
            c.begin(label, [threads.div_ceil(256), 1, 1], [256, 1, 1], 0);
            c.input(&words(&gather(from, to)));
            c.in_out(&words(&init), &words(&after));
            c.input(&u32s(&slots[..seats_n]));
            c.input(&words(&weights));
            c.output(&words(&expected_out));
            c.u32(TAPS as u32);
            c.u32(channels as u32);
            c.u32(seats_n as u32);
            c.u32((to - from) as u32);
            c.end();
        }
        c.finish();
        return;
    }
    let kernel = delta_rule_f32(Target::Sm121a, width as u32).unwrap();
    let mut c = Cases::new(&args[2], &kernel.descriptor.name, kernel.image.text());
    let conv_out: Vec<f32> = (0..M * channels).map(|_| rng.unit(1.5)).collect();
    let z: Vec<f32> = (0..M * inner).map(|_| rng.unit(3.0)).collect();
    let alpha: Vec<f32> = (0..M * VH).map(|_| rng.unit(2.0)).collect();
    let beta: Vec<f32> = (0..M * VH).map(|_| rng.unit(3.0)).collect();
    let dt_bias: Vec<f32> = (0..VH).map(|_| rng.unit(1.0)).collect();
    let a: Vec<f32> = (0..VH)
        .map(|_| -(0.5 + 6.0 * (rng.unit(1.0) * 0.5 + 0.5)))
        .collect();
    let norm: Vec<f32> = (0..width).map(|_| 0.5 + rng.unit(0.5)).collect();
    let state: Vec<f32> = (0..SLOTS * VH * width * width)
        .map(|_| rng.unit(0.3))
        .collect();
    let (eps, scale) = (1e-6f32, 1.0 / (width as f32).sqrt());
    let key_span = KH * width;
    let mut after = state.clone();
    let mut expected = vec![0f32; M * inner];
    for r in 0..M {
        for h in 0..VH {
            let kh = h % KH;
            let base = r * channels;
            let q = &conv_out[base + kh * width..base + (kh + 1) * width];
            let k = &conv_out[base + key_span + kh * width..base + key_span + (kh + 1) * width];
            let v =
                &conv_out[base + 2 * key_span + h * width..base + 2 * key_span + (h + 1) * width];
            let s0 = (slots[r] as usize * VH + h) * width * width;
            let out = delta_rule_reference(
                q,
                k,
                v,
                alpha[r * VH + h],
                beta[r * VH + h],
                dt_bias[h],
                a[h],
                &norm,
                &z[(r * VH + h) * width..(r * VH + h + 1) * width],
                &mut after[s0..s0 + width * width],
                eps,
                scale,
                OutputGate::Silu,
            );
            expected[(r * VH + h) * width..(r * VH + h + 1) * width].copy_from_slice(&out);
        }
    }
    for (label, used) in orders() {
        let mut exp_state = state.clone();
        for &r in &used {
            for h in 0..VH {
                let s0 = (slots[r] as usize * VH + h) * width * width;
                exp_state[s0..s0 + width * width].copy_from_slice(&after[s0..s0 + width * width]);
            }
        }
        let rows = |v: &[f32], w: usize| {
            used.iter()
                .flat_map(|&r| v[r * w..(r + 1) * w].to_vec())
                .collect::<Vec<f32>>()
        };
        let g = delta_launch_config(used.len() as u32, VH as u32, width as u32).unwrap();
        c.begin(label, g.grid, g.block, 0);
        c.input(&words(&rows(&conv_out, channels)));
        c.input(&words(&rows(&z, inner)));
        c.input(&words(&rows(&alpha, VH)));
        c.input(&words(&rows(&beta, VH)));
        c.input(&words(&dt_bias));
        c.input(&words(&a));
        c.input(&words(&norm));
        c.in_out(&words(&state), &words(&exp_state));
        c.input(&u32s(&used.iter().map(|&r| slots[r]).collect::<Vec<_>>()));
        c.output(&words(&rows(&expected, inner)));
        c.u32(VH as u32);
        c.u32(KH as u32);
        c.u32(used.len() as u32);
        c.u32(1);
        c.u32(VH as u32);
        c.f32(eps);
        c.f32(scale);
        c.end();
    }
    // Prefill: S seats with T consecutive tokens each (rows `seat * T + t`), whole and as two chunks.
    let (seats_n, steps_n) = (4usize, 6usize);
    let conv2: Vec<f32> = (0..seats_n * steps_n * channels)
        .map(|_| rng.unit(1.5))
        .collect();
    let z2: Vec<f32> = (0..seats_n * steps_n * inner)
        .map(|_| rng.unit(3.0))
        .collect();
    let alpha2: Vec<f32> = (0..seats_n * steps_n * VH).map(|_| rng.unit(2.0)).collect();
    let beta2: Vec<f32> = (0..seats_n * steps_n * VH).map(|_| rng.unit(3.0)).collect();
    let advance = |st: &[f32], from: usize, to: usize| {
        let mut st = st.to_vec();
        let mut out = Vec::new();
        #[allow(clippy::needless_range_loop)]
        for seat in 0..seats_n {
            for t in from..to {
                let r = seat * steps_n + t;
                for h in 0..VH {
                    let kh = h % KH;
                    let base = r * channels;
                    let q = &conv2[base + kh * width..base + (kh + 1) * width];
                    let k =
                        &conv2[base + key_span + kh * width..base + key_span + (kh + 1) * width];
                    let v = &conv2
                        [base + 2 * key_span + h * width..base + 2 * key_span + (h + 1) * width];
                    let s0 = (slots[seat] as usize * VH + h) * width * width;
                    out.extend(delta_rule_reference(
                        q,
                        k,
                        v,
                        alpha2[r * VH + h],
                        beta2[r * VH + h],
                        dt_bias[h],
                        a[h],
                        &norm,
                        &z2[(r * VH + h) * width..(r * VH + h + 1) * width],
                        &mut st[s0..s0 + width * width],
                        eps,
                        scale,
                        OutputGate::Silu,
                    ));
                }
            }
        }
        (out, st)
    };
    let rows_of = |v: &[f32], w: usize, from: usize, to: usize| -> Vec<f32> {
        (0..seats_n)
            .flat_map(|seat| (from..to).flat_map(move |t| (0..w).map(move |i| (seat, t, i))))
            .map(|(seat, t, i)| v[(seat * steps_n + t) * w + i])
            .collect()
    };
    let mut chain = state.clone();
    for (label, from, to) in [
        ("prefill_whole_t6", 0usize, 6usize),
        ("prefill_chunk1_t2", 0, 2),
        ("prefill_chunk2_t4", 2, 6),
    ] {
        let init = if label == "prefill_chunk2_t4" {
            chain.clone()
        } else {
            state.clone()
        };
        let (out, after) = advance(&init, from, to);
        if label == "prefill_chunk1_t2" {
            chain = after.clone();
        }
        let g = delta_launch_config(seats_n as u32, VH as u32, width as u32).unwrap();
        c.begin(label, g.grid, g.block, 0);
        c.input(&words(&rows_of(&conv2, channels, from, to)));
        c.input(&words(&rows_of(&z2, inner, from, to)));
        c.input(&words(&rows_of(&alpha2, VH, from, to)));
        c.input(&words(&rows_of(&beta2, VH, from, to)));
        c.input(&words(&dt_bias));
        c.input(&words(&a));
        c.input(&words(&norm));
        c.in_out(&words(&init), &words(&after));
        c.input(&u32s(&slots[..seats_n]));
        c.output(&words(&out));
        c.u32(VH as u32);
        c.u32(KH as u32);
        c.u32(seats_n as u32);
        c.u32((to - from) as u32);
        c.u32(VH as u32);
        c.f32(eps);
        c.f32(scale);
        c.end();
    }
    c.finish();
}
