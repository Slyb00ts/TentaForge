// =============================================================================
// File: tests.rs
// Description: The GDP programs of a prompt block against the one-token programs, as text and on a card.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::block
// =============================================================================

use super::super::{nano_gate, nano_opening, nano_rates};
use super::*;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];

fn refused_unless_exact<const N: usize>(
    grid: fn(usize, [usize; N]) -> Option<LaunchConfig>,
    tokens: usize,
    bytes: [usize; N],
    blocks: [u32; 3],
    warps: u32,
) {
    // A table of runs may have any whole number of entries up to the pass's rows.
    let whole = |i: usize, wrong: usize| {
        bytes[i] < RUN * (MOST_RUNS + 1)
            && wrong.is_multiple_of(RUN)
            && (1..=MOST_RUNS.min(tokens)).contains(&(wrong / RUN))
    };
    let shape = grid(tokens, bytes).unwrap();
    assert_eq!([shape.grid, shape.block], [blocks, [32, warps, 1]]);
    for i in 0..N {
        for wrong in [0, bytes[i] - 1, bytes[i] + 1, usize::MAX] {
            let mut views = bytes;
            views[i] = wrong;
            assert!(!whole(i, wrong));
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
        let [planes, rates, row] = [67584, 384, 6144].map(|bytes| bytes * t);
        for runs in 1..=MOST_RUNS.min(t) {
            let (table, views) = (RUN * runs, runs as u32);
            let bytes = [planes, 270336, table, rates, row];
            refused_unless_exact(nano_recurrence_rows_grid, t, bytes, [48, views, 1], 8);
            let bytes = [planes / 2, 270336, table, rates, row];
            refused_unless_exact(nano_recurrence_halves_grid, t, bytes, [48, views, 1], 8);
            let bytes = [planes, table];
            refused_unless_exact(nano_history_rows_grid, t, bytes, [132, views, 1], 1);
            let bytes = [planes / 2, table];
            refused_unless_exact(nano_history_halves_grid, t, bytes, [132, views, 1], 1);
        }
        refused_unless_exact(nano_rates_rows_grid, t, [rates, 192, rates], [3, n, 1], 1);
        let views = [row, row, 6144, row];
        refused_unless_exact(nano_gate_rows_grid, t, views, [24, n, 1], 1);
        refused_unless_exact(nano_gate_single_grid, t, views, [3, n.div_ceil(8), 1], 8);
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
        let [one, rows] = [nano_rates(target), nano_rates_rows(target)].map(Result::unwrap);
        let expected = arithmetic(&one);
        assert!(expected.len() > 20);
        assert_eq!(arithmetic(&rows), expected);
        assert_eq!(rows.descriptor.bounds.exact_block, Some([32, 1, 1]));
        // A lane of the rows' gate opens its two values itself.
        let [gate, opening, rows] = [
            nano_gate(target),
            nano_opening(target),
            nano_gate_rows(target),
        ]
        .map(Result::unwrap);
        let mut expected = arithmetic(&gate);
        let mut opens = arithmetic(&opening);
        let widened = opens.remove(0);
        assert!(widened.starts_with("cvt.f64.f32") && opens.len() > 20);
        expected.extend(opens.iter().chain(&opens).cloned());
        let mut found = arithmetic(&rows);
        for list in [&mut expected, &mut found] {
            list.sort();
        }
        assert_eq!(found, expected);
        assert_eq!(rows.descriptor.bounds.exact_block, Some([32, 1, 1]));
    }
}

/// The program for rows that may be taken back has the other one's arithmetic and lacks its store of the states alone.
#[test]
fn a_row_that_may_be_taken_back_stores_no_state() {
    for target in TARGETS {
        let programs = [nano_recurrence_rows(target), nano_recurrence_unsure(target)];
        let [sure, unsure] = programs.map(Result::unwrap);
        assert_eq!(arithmetic(&unsure), arithmetic(&sure));
        let stores = |kernel: &PtxKernel| {
            let text = kernel.image.text();
            let steps = text.split_once("step_state:").unwrap().1;
            steps.matches("st.global").count()
        };
        assert_eq!([&sure, &unsure].map(stores), [10, 2]);
    }
}

/// The programs over planes in FP16 widen each value as it comes and have the others' arithmetic.
#[test]
fn a_plane_in_fp16_is_widened_and_nothing_else_changes() {
    for target in TARGETS {
        let pairs = [
            (
                nano_recurrence_rows(target),
                nano_recurrence_halves(target),
                2 * 40,
            ),
            (nano_history_rows(target), nano_history_halves(target), 12),
        ];
        for (whole, halved, values) in pairs {
            let [whole, halved] = [whole, halved].map(Result::unwrap);
            let loads = |kernel: &PtxKernel| count(kernel.image.text(), ["ld.global.b16"]);
            assert_eq!([&whole, &halved].map(loads), [[0], [values]]);
            let mut found = arithmetic(&halved);
            let all = found.len();
            found.retain(|line| !line.contains("cvt.f32.f16"));
            assert_eq!((all - found.len(), found), (values, arithmetic(&whole)));
        }
    }
}

fn count<const N: usize>(part: &str, ops: [&str; N]) -> [usize; N] {
    ops.map(|op| part.matches(op).count())
}

#[test]
fn the_two_sides_of_the_recurrence_change_places_at_one_barrier() {
    for target in TARGETS {
        let kernel = nano_recurrence_rows(target).unwrap();
        let bounds = &kernel.descriptor.bounds;
        assert_eq!(bounds.exact_block, Some([32, 8, 1]));
        assert_eq!(bounds.static_shared_bytes, 2 * 8 * 2576);
        let text = kernel.image.text();
        let (mix, step) = text.split_once("step_state:").unwrap();
        let ops = [
            "ld.global",
            "st.global",
            "st.shared",
            "ld.shared",
            "bar.sync",
        ];
        // The run's entry, the taps, the rows before the run, and a whole tile with one rate, asked for before and inside
        // the loop.
        let (start, tile) = mix.split_once("mix_tile:").unwrap();
        assert_eq!(count(start, ops), [3 + 20 + 15 + 41, 0, 0, 0, 0]);
        // Both roads store the same 40 cells, and the last warp the rate.
        assert_eq!(count(tile, ops), [41, 0, 2 * 40 + 1, 0, 1]);
        let (short, long) = tile.split_once("mix_long:").unwrap();
        // The short road has no conversion, no slow division and no slow root.
        assert_eq!(count(short, ["div.", "sqrt.rn", "cvt."]), [0, 0, 0]);
        assert_eq!(count(long, ["div.rn", "sqrt.rn"]), [8 * (5 + 4), 8]);

        let (start, rest) = step.split_once("step_tile:").unwrap();
        let (between, rest) = rest.split_once("step_token:").unwrap();
        let (token, end) = rest.split_once("bra step_token;").unwrap();
        assert_eq!(count(start, ops), [8, 0, 0, 0, 0]);
        // The rates, the values of two rows and two keys of the tile's first token.
        assert_eq!(count(between, ops), [0, 0, 0, 3 + 8, 1]);
        // Four planes, the rates and the values; the answer of the token before.
        assert_eq!(count(token, ops), [0, 1, 0, 16 + 3, 0]);
        // Three meetings for both rows a key, and those of the answer.
        assert_eq!(count(token, ["shfl."]), [3 * 6 + 3]);
        assert_eq!(count(end, ops), [0, 1 + 8, 0, 0, 0]);
    }
}

/// A short block moves a plane into the next, so no store may come before a read.
#[test]
fn the_history_is_read_before_it_moves() {
    let kernel = nano_history_rows(Target::Sm121a).unwrap();
    let text = kernel.image.text();
    // The run's entry, then four reads and four stores a plane.
    assert_eq!(count(text, ["ld.global", "st.global"]), [3 + 12, 12]);
    assert!(text.rfind("ld.global").unwrap() < text.find("st.global").unwrap());
}

/// The exponential of the short road takes its turns out of a sum, `exp_reference` out of two conversions.
#[test]
fn both_exponentials_of_the_mix_are_one() {
    let shift = 12_582_912_f32;
    let turns = |c: f32| {
        let moved = c * std::f32::consts::LOG2_E + shift;
        (moved - shift, moved.to_bits().wrapping_add(127) << 23)
    };
    // Every seventh number from the smallest that counts to 88, on both sides of zero.
    for bits in (0x3000_0000_u32..=0x42B0_0000).step_by(7) {
        for c in [f32::from_bits(bits), -f32::from_bits(bits).min(87.)] {
            let kf = (c * std::f32::consts::LOG2_E).round_ties_even();
            let scale = ((kf as i32 + 127) as u32) << 23;
            let (found, moved) = turns(c);
            assert!(found == kf && moved == scale, "{c}");
        }
    }
}

/// The sums that lanes end with in `halved_sums` are those of a whole butterfly, and `halved_lane` says whose they are.
#[test]
fn every_token_of_a_tile_finds_its_sum() {
    let parts: [[f32; 32]; 8] = std::array::from_fn(|t| {
        std::array::from_fn(|i| ((t * 32 + i) as f32 * 0.37).sin() * 10_f32.powi(i as i32 % 5))
    });
    let mut held: [Vec<f32>; 32] =
        std::array::from_fn(|lane| parts.iter().map(|part| part[lane]).collect());
    for d in [16, 8, 4] {
        let pick = |lane: usize, upper: bool| -> Vec<f32> {
            held[lane]
                .chunks(2)
                .map(|p| p[usize::from(upper)])
                .collect()
        };
        held = std::array::from_fn(|lane| {
            let upper = lane & d != 0;
            let [own, other] = [lane, lane ^ d].map(|lane| pick(lane, upper));
            own.iter().zip(other).map(|(a, b)| a + b).collect()
        });
    }
    for d in [2, 1] {
        held = std::array::from_fn(|lane| vec![held[lane][0] + held[lane ^ d][0]]);
    }
    for (t, part) in parts.iter().enumerate() {
        let mut lanes = *part;
        for d in [16, 8, 4, 2, 1] {
            lanes = std::array::from_fn(|i| lanes[i] + lanes[i ^ d]);
        }
        for found in &held[halved_lane(t)..][..4] {
            assert_eq!(found[0].to_bits(), lanes[0].to_bits(), "{t}");
        }
    }
}

#[test]
fn the_binary32_gate_is_close_to_the_gate_and_keeps_what_is_no_number() {
    let kernel = nano_gate_single(Target::Sm121a).unwrap();
    assert_eq!(kernel.descriptor.bounds.exact_block, Some([32, 8, 1]));
    assert_eq!(count(kernel.image.text(), [".f64"]), [0]);
    let wave = |seed: f32| std::array::from_fn(|i| ((i as f32 + seed) * 0.71).sin() * 4.);
    let [result, gate, gain]: [[f32; 64]; 3] = [1., 80., 200.].map(wave);
    let out = nano_gate_single_reference(&result, &gate, &gain);
    let cells: [f64; 64] = std::array::from_fn(|i| {
        let [r, g] = [result[i], gate[i]].map(f64::from);
        r * g / (1. + (-g).exp())
    });
    let root = (cells.iter().map(|c| c * c).sum::<f64>() / 64. + 1e-5).sqrt();
    for ((out, cell), gain) in out.iter().zip(cells).zip(gain) {
        let exact = cell / root * f64::from(gain);
        assert!((f64::from(*out) - exact).abs() <= 1e-6 * exact.abs().max(1e-3));
    }
    for wrong in [f32::NAN, f32::INFINITY, 1e30] {
        let mut result = result;
        result[5] = wrong;
        let out = nano_gate_single_reference(&result, &gate, &gain);
        assert!(out.iter().all(|v| v.is_nan()), "{wrong}");
    }
}

/// Lanes 16 and 8 apart in `nano_delta_f32` are partial sums of one lane in `nano_recurrence_rows`.
#[test]
fn eight_lanes_meet_as_thirty_two_do() {
    let mut seed = 142_u32;
    let mut plain = 0;
    for _ in 0..4096 {
        let parts: [f32; 32] = std::array::from_fn(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let wide = if i % 3 == 0 { 4096. } else { 1. };
            ((seed >> 8) as f32 / (1 << 23) as f32 - 1.) * wide
        });
        let mut lanes = parts;
        for d in [16, 8, 4, 2, 1] {
            lanes = std::array::from_fn(|i| lanes[i] + lanes[i ^ d]);
        }
        let mut few: [f32; 8] =
            std::array::from_fn(|i| (parts[i] + parts[i + 16]) + (parts[i + 8] + parts[i + 24]));
        for d in [4, 2, 1] {
            few = std::array::from_fn(|i| few[i] + few[i ^ d]);
        }
        let expected = lanes[0].to_bits();
        assert!(lanes.iter().chain(&few).all(|v| v.to_bits() == expected));
        plain += usize::from(parts.iter().sum::<f32>().to_bits() == expected);
    }
    // The order shows in most of these sums.
    assert!(plain < 2048);
}

/// Hardware run. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) mod card {
    use super::super::super::{
        nano_convolution, nano_convolution_grid, nano_delta_f32, nano_delta_grid, nano_gate_grid,
        nano_opening_grid, nano_rates_grid,
    };
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
    use std::sync::Arc;

    pub(in super::super) struct Bench {
        pub(in super::super) card: Arc<Card>,
        modules: ModuleMap,
        seed: u32,
    }

    impl Bench {
        pub(in super::super) fn load(
            &self,
            kernel: Result<PtxKernel, EmitError>,
        ) -> Arc<LoadedKernel> {
            let kernel = kernel.unwrap();
            let loaded = self
                .modules
                .load(&self.card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        }

        pub(in super::super) fn noise(&mut self, count: usize, range: f32) -> Vec<f32> {
            let mut next = || {
                self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((self.seed >> 8) as f32 / (1 << 23) as f32 - 1.) * range
            };
            (0..count).map(|_| next()).collect()
        }

        pub(in super::super) fn buffer(&self, values: &[f32]) -> DeviceBuffer {
            let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = self.card.alloc(bytes.len()).unwrap();
            buffer.write(&bytes).unwrap();
            buffer
        }
    }

    pub(in super::super) fn words(buffer: &DeviceBuffer) -> Vec<u32> {
        let mut bytes = vec![0; buffer.len()];
        buffer.read(&mut bytes).unwrap();
        let words = bytes.as_chunks::<4>().0;
        words.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }

    pub(in super::super) fn same(rows: &DeviceBuffer, one: &DeviceBuffer, case: &str) {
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

    pub(in super::super) fn bench() -> (Bench, Target) {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let seed = 142;
        (
            Bench {
                card,
                modules,
                seed,
            },
            target,
        )
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_gdp_block_answers_the_one_token_programs_bits_on_a_card() {
        let (mut bench, target) = bench();
        let conv = bench.load(nano_convolution(target));
        let rates = bench.load(nano_rates(target));
        let gate = bench.load(nano_gate(target));
        let opening = bench.load(nano_opening(target));
        let delta = bench.load(nano_delta_f32(target, 24));
        let recurrence = bench.load(nano_recurrence_rows(target));
        let unsure = bench.load(nano_recurrence_unsure(target));
        let history_rows = bench.load(nano_history_rows(target));
        let rates_rows = bench.load(nano_rates_rows(target));
        let gate_rows = bench.load(nano_gate_rows(target));
        // The last blocks hold values that the short road of the mix hands to the long one.
        let lengths = [
            1, 2, 3, 5, 8, 9, 10, 11, 15, 16, 17, 33, 63, 64, 65, 127, 128, 255,
        ];
        let blocks = lengths.map(|t| (t, 6.)).into_iter();
        let cases = blocks.chain([(MOST_TOKENS, 6.), (17, 0.), (33, 1e-19), (40, 90.)]);
        // Every block is one run, and once more the runs of several seats, the last of which has the rows left over.
        let cases = cases.flat_map(|(t, range)| {
            let several = [1, 2, 3, 8, 32].into_iter().filter(move |&runs| runs <= t);
            several.map(move |runs| (t, range, runs))
        });
        for (t, range, runs) in cases {
            let ends: Vec<_> = (1..runs).chain([t]).collect();
            let seat_of = |token: usize| ends.iter().position(|&end| token < end).unwrap();
            let count = Arg::U32(t as u32);
            let mut qkv = bench.noise(16896 * t, range);
            if range == 0. {
                // One head of one token has values, and the rest of the block has none.
                let some = bench.noise(128, 1e9);
                qkv[16896 * 9 + 256..][..128].copy_from_slice(&some);
            }
            let projected = bench.noise(96 * t, 4.);
            let filter = bench.noise(16896 * 4, 0.7);
            let lags = bench.noise(16896 * 3 * runs, 3.);
            let mut scales = bench.noise(48, 2.);
            for v in &mut scales[24..] {
                *v = -v.abs();
            }
            // One head's log decay falls on both sides of the -87 where its exponential is halved.
            scales[24] = -40.;
            let start = bench.noise(24 * 64 * 128 * runs, 0.5);
            let gates = bench.noise(1536 * t, 4.);
            let norm = bench.noise(1536, 2.);

            let filter = bench.buffer(&filter);
            let scales = bench.buffer(&scales);
            let norm = bench.buffer(&norm);
            // One arm's history, rates, state, result and gated rows.
            let arm = || {
                let zeros = |n: usize| bench.buffer(&vec![0.; n * t]);
                [
                    bench.buffer(&lags),
                    zeros(96),
                    bench.buffer(&start),
                    zeros(1536),
                    zeros(1536),
                ]
            };
            let [one, block] = [arm(), arm()];
            let mixed = bench.buffer(&vec![0.; 16896]);
            let opened = bench.buffer(&vec![0.; 2 * 1536]);

            let row_inputs = [&qkv, &projected, &gates].map(|v| bench.buffer(v));
            let [history, rate, state, result, gated] = &one;
            for i in 0..t {
                let row = |b: &'_ DeviceBuffer, bytes: usize| {
                    Arg::U64(b.view(i * bytes, bytes).unwrap().address())
                };
                let [x, p, g] = &row_inputs;
                let seat = seat_of(i);
                let history = &history.view(202752 * seat, 202752).unwrap();
                let state = &state.view(786432 * seat, 786432).unwrap();
                conv.launch(
                    &nano_convolution_grid([67584, filter.len(), history.len(), 67584]).unwrap(),
                    &[
                        row(x, 67584),
                        Arg::Ptr(&filter),
                        Arg::View(history),
                        Arg::Ptr(&mixed),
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
                            Arg::Ptr(&mixed),
                            row(rate, 384),
                            Arg::View(state),
                            row(result, 6144),
                            Arg::U32(1),
                        ],
                        None,
                    )
                    .unwrap();
                opening
                    .launch(
                        &nano_opening_grid([6144, opened.len()]).unwrap(),
                        &[row(g, 6144), Arg::Ptr(&opened)],
                        None,
                    )
                    .unwrap();
                gate.launch(
                    &nano_gate_grid([6144, 6144, opened.len(), norm.len(), 6144]).unwrap(),
                    &[
                        row(result, 6144),
                        row(g, 6144),
                        Arg::Ptr(&opened),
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
            let [history, rate, state, result, gated] = &block;
            rates_rows
                .launch(
                    &nano_rates_rows_grid(t, [p.len(), scales.len(), rate.len()]).unwrap(),
                    &[Arg::Ptr(&p), Arg::Ptr(&scales), Arg::Ptr(rate), count],
                    None,
                )
                .unwrap();
            // The records of the seats, each a matrix some way in and a history behind it.
            const RECORD: usize = 1 << 20;
            let [matrices, histories] = [4096, 4096 + 786_432];
            let records = bench.card.alloc(RECORD * runs).unwrap();
            let planes = [(state, matrices, 786_432), (history, histories, 202_752)];
            for (seat, (plane, at, bytes)) in (0..runs).flat_map(|i| planes.map(|p| (i, p))) {
                let own = plane.alias(bytes * seat, bytes).unwrap();
                records
                    .view(RECORD * seat, RECORD)
                    .unwrap()
                    .write_peer(at, &own)
                    .unwrap();
            }
            let entries: Vec<_> = (0..runs)
                .map(|seat| {
                    let first = if seat == 0 { 0 } else { ends[seat - 1] };
                    let record = records.view(RECORD * seat, 16).unwrap().address();
                    nano_run(record, [first, ends[seat] - first].map(|n| n as u32))
                })
                .collect();
            let table = bench.card.alloc(RUN * runs).unwrap();
            table.write(entries.as_flattened()).unwrap();
            let views = [&x, &filter, &table, rate, result];
            let [a, b, c, d, e] = views.map(Arg::Ptr);
            // The rows once as if they might be taken back. What this wrote of a record would show in the pass behind it.
            const PART: usize = 256;
            let own = nano_unsure_room(t);
            let room = bench.card.alloc(PART + own).unwrap();
            let word = bench.card.alloc(8).unwrap();
            word.write(&room.view(0, 16).unwrap().address().to_le_bytes())
                .unwrap();
            let answers = bench.buffer(&vec![0.; 1536 * t]);
            let places = [matrices, histories, PART].map(|at| Arg::U64(at as u64));
            let [matrix, before, part] = places;
            let args = [a, b, c, d, Arg::Ptr(&answers), count, matrix, before];
            let args = [args.as_slice(), &[Arg::Ptr(&word), part]].concat();
            let grid = nano_recurrence_rows_grid(t, views.map(DeviceBuffer::len)).unwrap();
            unsure.launch(&grid, &args, None).unwrap();
            recurrence
                .launch(
                    &nano_recurrence_rows_grid(t, views.map(DeviceBuffer::len)).unwrap(),
                    &[
                        a,
                        b,
                        c,
                        d,
                        e,
                        count,
                        Arg::U64(matrices as u64),
                        Arg::U64(histories as u64),
                    ],
                    None,
                )
                .unwrap();
            history_rows
                .launch(
                    &nano_history_rows_grid(t, [x.len(), table.len()]).unwrap(),
                    &[
                        Arg::Ptr(&x),
                        Arg::Ptr(&table),
                        count,
                        Arg::U64(histories as u64),
                    ],
                    None,
                )
                .unwrap();
            for (seat, (plane, at, bytes)) in (0..runs).flat_map(|i| planes.map(|p| (i, p))) {
                let kept = records.alias(RECORD * seat + at, bytes).unwrap();
                plane
                    .view(bytes * seat, bytes)
                    .unwrap()
                    .write_peer(0, &kept)
                    .unwrap();
            }
            let case = format!("of {t} tokens of {runs} seats in {range} that may be taken back");
            same(&answers, result, &format!("results {case}"));
            let [copied, rated] = [(0, x.len()), (x.len(), rate.len())]
                .map(|(at, bytes)| room.alias(PART + at, bytes).unwrap());
            same(&copied, &x, &format!("planes {case}"));
            same(&rated, rate, &format!("rates {case}"));
            let views = [result, g, &norm, gated];
            gate_rows
                .launch(
                    &nano_gate_rows_grid(t, views.map(DeviceBuffer::len)).unwrap(),
                    &views.map(Arg::Ptr),
                    None,
                )
                .unwrap();
            let names = ["history", "rates", "state", "result", "gated"];
            for ((name, rows), one) in names.iter().zip(&block).zip(&one) {
                let case = format!("{name} of {t} tokens of {runs} seats in {range}");
                same(rows, one, &case);
            }
        }
    }

    /// Planes in FP16 leave the states, the histories and the results that their values leave in FP32.
    #[test]
    #[ignore = "opens card 0"]
    fn planes_in_fp16_have_the_bits_of_their_values_in_binary32_on_a_card() {
        let (mut bench, target) = bench();
        let state = [nano_recurrence_rows(target), nano_recurrence_halves(target)];
        let history = [nano_history_rows(target), nano_history_halves(target)];
        let [state, history] = [state, history].map(|both| both.map(|kernel| bench.load(kernel)));
        const RECORD: usize = 786_432 + 202_752;
        for (t, runs) in [
            (1, 1),
            (2, 1),
            (9, 2),
            (40, 3),
            (255, 1),
            (MOST_TOKENS, 1),
            (MOST_TOKENS, 8),
        ] {
            let values = bench.noise(16896 * t, 6.);
            let halves: Vec<u8> = { values.iter() }
                .flat_map(|&v| tenta_quant::f32_to_fp16(v).to_le_bytes())
                .collect();
            let widened: Vec<f32> = { halves.as_chunks::<2>().0.iter() }
                .map(|v| tenta_quant::fp16_to_f32(u16::from_le_bytes(*v)))
                .collect();
            let whole = bench.buffer(&widened);
            let narrow = bench.card.alloc(halves.len()).unwrap();
            narrow.write(&halves).unwrap();
            let filter = bench.noise(16896 * 4, 0.7);
            let rates: Vec<f32> = bench.noise(96 * t, 4.).iter().map(|v| -v.abs()).collect();
            let start = bench.noise(RECORD / 4 * runs, 0.5);
            let [filter, rates] = [filter, rates].map(|v| bench.buffer(&v));
            let count = Arg::U32(t as u32);
            let forms = [&whole, &narrow];
            let arms = forms.iter().zip([0, 1]).map(|(planes, arm)| {
                let records = bench.buffer(&start);
                let entries: Vec<_> = (0..runs)
                    .map(|seat| {
                        let [first, end] = [seat, seat + 1].map(|i| t * i / runs);
                        let record = records.view(RECORD * seat, 16).unwrap().address();
                        nano_run(record, [first, end - first].map(|n| n as u32))
                    })
                    .collect();
                let table = bench.card.alloc(RUN * runs).unwrap();
                table.write(entries.as_flattened()).unwrap();
                let results = bench.buffer(&vec![0.; 1536 * t]);
                let views = [*planes, &filter, &table, &rates, &results];
                let grid = [nano_recurrence_rows_grid, nano_recurrence_halves_grid][arm];
                let grid = grid(t, views.map(DeviceBuffer::len)).unwrap();
                let places = [count, Arg::U64(0), Arg::U64(786_432)];
                let args = [views.map(Arg::Ptr).as_slice(), &places].concat();
                state[arm].launch(&grid, &args, None).unwrap();
                let grid = [nano_history_rows_grid, nano_history_halves_grid][arm];
                let grid = grid(t, [planes.len(), table.len()]).unwrap();
                let args = [Arg::Ptr(planes), Arg::Ptr(&table), count, Arg::U64(786_432)];
                history[arm].launch(&grid, &args, None).unwrap();
                [records, results]
            });
            let [whole, narrow] = arms.collect::<Vec<_>>().try_into().ok().unwrap();
            for (name, (one, other)) in ["records", "results"].iter().zip(whole.iter().zip(&narrow))
            {
                same(other, one, &format!("{name} of {t} tokens of {runs} seats"));
            }
        }
    }

    /// The bits of the definition for each head, whatever the block, and a head without a number stays alone.
    #[test]
    #[ignore = "opens card 0"]
    fn the_binary32_gate_is_its_definition_on_a_card() {
        let (mut bench, target) = bench();
        let gate = bench.load(nano_gate_single(target));
        let most = 65;
        let [mut result, gates] = [6., 9.].map(|range| bench.noise(1536 * most, range));
        let gain = bench.noise(1536, 2.);
        let wrong = [(3, 1, f32::NAN), (8, 0, f32::INFINITY), (9, 23, 1e30)];
        for (token, head, value) in wrong {
            result[1536 * token + 64 * head + 37] = value;
        }
        let head = |from: &[f32], at: usize| from[64 * at..].first_chunk().copied().unwrap();
        let expected: Vec<f32> = (0..24 * most)
            .flat_map(|i| {
                nano_gate_single_reference(
                    &head(&result, i),
                    &head(&gates, i),
                    &head(&gain, i % 24),
                )
            })
            .collect();
        let gain = bench.buffer(&gain);
        // Blocks from the first token on, and the last token by itself.
        let cases = [1, 2, 7, 8, 9, 16, 17, most].map(|t| (0, t));
        for (from, t) in cases.into_iter().chain([(most - 1, 1), (9, 1)]) {
            let part = 1536 * from..1536 * (from + t);
            let rows = [&result, &gates].map(|v| bench.buffer(&v[part.clone()]));
            let out = bench.buffer(&vec![0.; 1536 * t]);
            let views = [&rows[0], &rows[1], &gain, &out];
            let [a, b, c, d] = views.map(Arg::Ptr);
            gate.launch(
                &nano_gate_single_grid(t, views.map(DeviceBuffer::len)).unwrap(),
                &[a, b, c, d, Arg::U32(t as u32)],
                None,
            )
            .unwrap();
            for (i, (found, wanted)) in words(&out).iter().zip(&expected[part]).enumerate() {
                let found = f32::from_bits(*found);
                let same = found.to_bits() == wanted.to_bits() || found.is_nan() && wanted.is_nan();
                assert!(same, "{t} tokens from {from}, value {i}: {found} {wanted}");
            }
        }
        assert!(expected.iter().filter(|v| v.is_nan()).count() == 64 * wrong.len());
    }

    /// The short road of the mix divides and takes roots with estimates of its own. Every mantissa of two binades has the
    /// bits of the card's rounded reciprocal and root, and of its rounded quotients under a scattered number and over the
    /// two divisors whose reciprocal is closest to a tie.
    #[test]
    #[ignore = "opens card 0"]
    fn the_short_division_and_root_are_rounded_on_a_card() {
        let (bench, target) = bench();
        let probe = bench.load(rounding_probe(target));
        let wrong = bench.buffer(&[0.; 5]);
        // 2^24 numbers from each of these on, at the ends and in the middle of the range that the mix lets in.
        for first in [1e-3_f32, 0.25, 1., 2_f32.powi(33), 2_f32.powi(90)] {
            let shape = LaunchConfig {
                grid: [1 << 14, 1, 1],
                block: [32, 32, 1],
                dynamic_shared_bytes: 0,
            };
            let args = [Arg::U32(first.to_bits()), Arg::Ptr(&wrong)];
            probe.launch(&shape, &args, None).unwrap();
            assert_eq!(words(&wrong), [0; 5], "from {first}");
        }
    }

    /// Counts the numbers whose short reciprocal, root and quotients differ from the rounded ones.
    fn rounding_probe(target: Target) -> Result<PtxKernel, EmitError> {
        let mut k = KernelBuilder::new(target, "nano_rounding_probe")?;
        k.exact_block([32, 32, 1])?;
        k.param("first", ArgKind::U32)?;
        k.param("wrong", ArgKind::Ptr)?;
        let bits = k.ld_param("first")?;
        let to = k.ld_param("wrong")?;
        let [at, one] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [x, over, exact] = std::array::from_fn(|_| k.reg(RegClass::F32));
        let other = k.reg(RegClass::Pred);
        k.line(format!("mov.u32 {at}, %ctaid.x;"));
        k.line(format!("mov.u32 {one}, %tid.y;"));
        k.line(format!("mad.lo.u32 {at}, {at}, 32, {one};"));
        k.line(format!("mov.u32 {one}, %tid.x;"));
        k.line(format!("mad.lo.u32 {at}, {at}, 32, {one};"));
        k.line(format!("add.u32 {at}, {at}, {bits};"));
        k.line(format!("mov.b32 {x}, {at};"));
        // Any mantissa in the binade of one, on either side of zero.
        k.line(format!("mul.lo.u32 {one}, {at}, 0x9E3779B1;"));
        k.line(format!("and.b32 {one}, {one}, 0x807FFFFF;"));
        k.line(format!("or.b32 {one}, {one}, 0x3F800000;"));
        k.line(format!("mov.b32 {over}, {one};"));
        let turn = reciprocal(&mut k, x);
        let mut short = vec![
            (turn, format!("rcp.rn.f32 {exact}, {x};")),
            (root(&mut k, x), format!("sqrt.rn.f32 {exact}, {x};")),
            (
                quotient(&mut k, over, x, turn),
                format!("div.rn.f32 {exact}, {over}, {x};"),
            ),
        ];
        for full in [0x3FFF_FFFF_u32, 0x407F_FFFF] {
            let d = k.reg(RegClass::F32);
            k.line(format!("mov.f32 {d}, 0f{full:08X};"));
            let turn = reciprocal(&mut k, d);
            let rounded = format!("div.rn.f32 {exact}, {x}, {d};");
            short.push((quotient(&mut k, x, d, turn), rounded));
        }
        for (i, (short, rounded)) in short.into_iter().enumerate() {
            k.line(rounded);
            k.line(format!("setp.neu.f32 {other}, {short}, {exact};"));
            k.line(format!(
                "@{other} atom.global.add.u32 {one}, [{to}+{}], 1;",
                4 * i
            ));
        }
        k.line("ret;");
        k.finish()
    }
}
