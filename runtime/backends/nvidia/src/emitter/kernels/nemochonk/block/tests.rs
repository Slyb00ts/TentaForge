// =============================================================================
// File: tests.rs
// Description: The GDP programs of a prompt block against the one-token programs, as text and on a card.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::block
// =============================================================================

use super::super::{nano_convolution, nano_gate, nano_rates};
use super::*;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];

fn refused_unless_exact<const N: usize>(
    grid: fn(usize, [usize; N]) -> Option<LaunchConfig>,
    tokens: usize,
    bytes: [usize; N],
    blocks: [u32; 3],
) {
    let shape = grid(tokens, bytes).unwrap();
    assert_eq!([shape.grid, shape.block], [blocks, [32, 1, 1]]);
    for i in 0..N {
        for wrong in [0, bytes[i] - 1, bytes[i] + 1, usize::MAX] {
            let mut views = bytes;
            views[i] = wrong;
            assert!(grid(tokens, views).is_none(), "{tokens} {i} {wrong}");
        }
    }
    for other in [0, tokens - 1, tokens + 1, MOST_TOKENS + 1, usize::MAX] {
        assert!(grid(other, bytes).is_none(), "{tokens} {other}");
    }
}

#[test]
fn a_launch_needs_the_exact_block() {
    for t in 1..=MOST_TOKENS {
        let n = t as u32;
        let planes = 67584 * t;
        refused_unless_exact(
            nano_convolution_rows_grid,
            t,
            [planes, 270336, 202752, planes],
            [132, 1, 1],
        );
        refused_unless_exact(nano_rates_rows_grid, t, [384 * t, 192, 384 * t], [3, n, 1]);
        let row = 6144 * t;
        refused_unless_exact(nano_gate_rows_grid, t, [row, row, 6144, row], [24, n, 1]);
    }
}

/// Every instruction that makes or moves a floating-point value between lanes, without its register numbers.
fn arithmetic(kernel: &PtxKernel) -> Vec<String> {
    let text = kernel.image.text();
    let wanted = [
        ".rn.", "cvt.", "neg.f", "min.f", "max.f", "testp.", "setp.", "shfl.",
    ];
    text.lines()
        .map(str::trim)
        .filter(|line| wanted.iter().any(|part| line.contains(part)) && !line.contains(".u32"))
        .map(|line| {
            line.split_whitespace()
                .map(|word| match word.split_once('%') {
                    Some((guard, name)) => {
                        let class = name.trim_end_matches(|c: char| !c.is_ascii_alphabetic());
                        format!("{guard}%{class}")
                    }
                    None => word.to_owned(),
                })
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

#[test]
fn a_token_has_the_one_token_programs_arithmetic() {
    for target in TARGETS {
        for (one, rows) in [
            (nano_convolution(target), nano_convolution_rows(target)),
            (nano_rates(target), nano_rates_rows(target)),
            (nano_gate(target), nano_gate_rows(target)),
        ] {
            let [one, rows] = [one, rows].map(Result::unwrap);
            let expected = arithmetic(&one);
            assert!(expected.len() > 20);
            assert_eq!(expected, arithmetic(&rows));
            assert_eq!(rows.descriptor.bounds.exact_block, Some([32, 1, 1]));
        }
    }
}

#[test]
fn the_convolution_reads_filters_and_history_once_a_block() {
    let kernel = nano_convolution_rows(Target::Sm121a).unwrap();
    let text = kernel.image.text();
    let (before, rest) = text.split_once("token:").unwrap();
    let (each, after) = rest.split_once("bra token;").unwrap();
    let count = |part: &str| ["ld.global", "st.global"].map(|op| part.matches(op).count());
    assert_eq!([before, each, after].map(count), [[28, 0], [4, 4], [0, 12]]);
}

/// Hardware run. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::super::super::{
        nano_convolution_grid, nano_delta_f32, nano_delta_grid, nano_gate_grid, nano_rates_grid,
    };
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
    use std::sync::Arc;

    struct Bench {
        card: Arc<Card>,
        modules: ModuleMap,
        seed: u32,
    }

    impl Bench {
        fn load(&self, kernel: Result<PtxKernel, EmitError>) -> Arc<LoadedKernel> {
            let kernel = kernel.unwrap();
            let loaded = self
                .modules
                .load(&self.card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        }

        fn noise(&mut self, count: usize, range: f32) -> Vec<f32> {
            let mut next = || {
                self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((self.seed >> 8) as f32 / (1 << 23) as f32 - 1.) * range
            };
            (0..count).map(|_| next()).collect()
        }

        fn buffer(&self, values: &[f32]) -> DeviceBuffer {
            let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = self.card.alloc(bytes.len()).unwrap();
            buffer.write(&bytes).unwrap();
            buffer
        }
    }

    fn words(buffer: &DeviceBuffer) -> Vec<u32> {
        let mut bytes = vec![0; buffer.len()];
        buffer.read(&mut bytes).unwrap();
        let words = bytes.as_chunks::<4>().0;
        words.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }

    fn same(rows: &DeviceBuffer, one: &DeviceBuffer, case: &str) {
        let [rows, one] = [rows, one].map(words);
        assert!(one.iter().all(|&v| f32::from_bits(v).is_finite()), "{case}");
        assert!(one.iter().any(|&v| v != 0), "{case}");
        let first = rows.iter().zip(&one).position(|(a, b)| a != b);
        assert_eq!((rows.len(), first), (one.len(), None), "{case}");
    }

    /// `[tokens, sum of widths]` rows as one `[tokens, width]` plane after the other.
    fn planes(rows: &[f32], widths: &[usize]) -> Vec<f32> {
        let whole = widths.iter().sum();
        let mut from = 0;
        let mut out = Vec::with_capacity(rows.len());
        for width in widths {
            for row in rows.chunks_exact(whole) {
                out.extend_from_slice(&row[from..from + width]);
            }
            from += width;
        }
        out
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_gdp_block_answers_the_one_token_programs_bits_on_a_card() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let mut bench = Bench {
            card,
            modules: ModuleMap::new(),
            seed: 142,
        };
        let conv = bench.load(nano_convolution(target));
        let rates = bench.load(nano_rates(target));
        let gate = bench.load(nano_gate(target));
        let delta = bench.load(nano_delta_f32(target, 24));
        let conv_rows = bench.load(nano_convolution_rows(target));
        let rates_rows = bench.load(nano_rates_rows(target));
        let gate_rows = bench.load(nano_gate_rows(target));
        for t in [1, 2, 3, 5, 8, 15, 16, 33, 64] {
            let count = Arg::U32(t as u32);
            let qkv = bench.noise(16896 * t, 6.);
            let projected = bench.noise(96 * t, 4.);
            let filter = bench.noise(16896 * 4, 0.7);
            let lags = bench.noise(16896 * 3, 3.);
            let mut scales = bench.noise(48, 2.);
            for v in &mut scales[24..] {
                *v = -v.abs();
            }
            let start = bench.noise(24 * 64 * 128, 0.5);
            let gates = bench.noise(1536 * t, 4.);
            let norm = bench.noise(1536, 2.);

            let filter = bench.buffer(&filter);
            let scales = bench.buffer(&scales);
            let norm = bench.buffer(&norm);
            // One arm's history, mixed rows, rates, state, result and gated rows.
            let arm = || {
                let zeros = |n: usize| bench.buffer(&vec![0.; n * t]);
                [
                    bench.buffer(&lags),
                    zeros(16896),
                    zeros(96),
                    bench.buffer(&start),
                    zeros(1536),
                    zeros(1536),
                ]
            };
            let [one, block] = [arm(), arm()];

            let row_inputs = [&qkv, &projected, &gates].map(|v| bench.buffer(v));
            let [history, mixed, rate, state, result, gated] = &one;
            for i in 0..t {
                let row = |b: &'_ DeviceBuffer, bytes: usize| {
                    Arg::U64(b.view(i * bytes, bytes).unwrap().address())
                };
                let [x, p, g] = &row_inputs;
                conv.launch(
                    &nano_convolution_grid([67584, filter.len(), history.len(), 67584]).unwrap(),
                    &[
                        row(x, 67584),
                        Arg::Ptr(&filter),
                        Arg::Ptr(history),
                        row(mixed, 67584),
                    ],
                    None,
                )
                .unwrap();
                rates
                    .launch(
                        &nano_rates_grid([384, scales.len(), 384]).unwrap(),
                        &[row(p, 384), Arg::Ptr(&scales), row(rate, 384)],
                        None,
                    )
                    .unwrap();
                delta
                    .launch(
                        &nano_delta_grid(24).unwrap(),
                        &[
                            row(mixed, 67584),
                            row(rate, 384),
                            Arg::Ptr(state),
                            row(result, 6144),
                            Arg::U32(1),
                        ],
                        None,
                    )
                    .unwrap();
                gate.launch(
                    &nano_gate_grid([6144, 6144, norm.len(), 6144]).unwrap(),
                    &[
                        row(result, 6144),
                        row(g, 6144),
                        Arg::Ptr(&norm),
                        row(gated, 6144),
                    ],
                    None,
                )
                .unwrap();
            }

            let x = bench.buffer(&planes(&qkv, &PLANES.map(|n| n as usize)));
            let p = bench.buffer(&planes(&projected, &[72, 24]));
            let g = &row_inputs[2];
            let [history, mixed, rate, state, result, gated] = &block;
            conv_rows
                .launch(
                    &nano_convolution_rows_grid(
                        t,
                        [x.len(), filter.len(), history.len(), mixed.len()],
                    )
                    .unwrap(),
                    &[
                        Arg::Ptr(&x),
                        Arg::Ptr(&filter),
                        Arg::Ptr(history),
                        Arg::Ptr(mixed),
                        count,
                    ],
                    None,
                )
                .unwrap();
            rates_rows
                .launch(
                    &nano_rates_rows_grid(t, [p.len(), scales.len(), rate.len()]).unwrap(),
                    &[Arg::Ptr(&p), Arg::Ptr(&scales), Arg::Ptr(rate), count],
                    None,
                )
                .unwrap();
            delta
                .launch(
                    &nano_delta_grid(24).unwrap(),
                    &[
                        Arg::Ptr(mixed),
                        Arg::Ptr(rate),
                        Arg::Ptr(state),
                        Arg::Ptr(result),
                        count,
                    ],
                    None,
                )
                .unwrap();
            gate_rows
                .launch(
                    &nano_gate_rows_grid(t, [result.len(), g.len(), norm.len(), gated.len()])
                        .unwrap(),
                    &[
                        Arg::Ptr(result),
                        Arg::Ptr(g),
                        Arg::Ptr(&norm),
                        Arg::Ptr(gated),
                    ],
                    None,
                )
                .unwrap();
            let names = ["history", "mixed", "rates", "state", "result", "gated"];
            for ((name, rows), one) in names.iter().zip(&block).zip(&one) {
                same(rows, one, &format!("{name} of {t} tokens"));
            }
        }
    }
}
