// =============================================================================
// File: chain_tests.rs
// Description: The chain words of the Metal graph engine: the engine's reading of a `g_map` operand agrees with the load's (`graph_host::side_modes`), and a group written by `group_step` from members that name unstored values gives, on the device, the bits of its members one by one.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_engine::chain::tests -- --include-ignored --test-threads=1
// =============================================================================

//! The load decides a group from dimensions (`graph_host::side_modes`, `graph_host::chain_plan`,
//! held by `graph_host_chain_tests.rs` without a device); the run writes its words from the
//! members' dispatches (`operand`, `group_step`). The first test holds the two readings of an
//! operand to one answer, the second runs written groups on the device.

use super::*;
use crate::graph_engine::{fill_map_merged, steps_of};
use crate::graph_host::side_modes;

/// The engine's mode of each operand of a broadcast operation, from the words it would dispatch.
fn engine_modes(out: &[u64], a: &[u64], b: &[u64]) -> [Option<u32>; 2] {
    let total = out.iter().product::<u64>() as u32;
    let mut words = [0_u32; WORDS];
    fill_map_merged(
        &mut words,
        out,
        &steps_of(a, out).expect("a"),
        &steps_of(b, out).expect("b"),
        1,
        total,
    )
    .expect("map words");
    [
        operand(&words, 17, 2, total).map(|o| o.mode),
        operand(&words, 25, 4, total).map(|o| o.mode),
    ]
}

/// **Mutation.** `CHAIN_RUN` 8 here and 4 in the kernel: half of a chain's elements are never written.
#[test]
fn the_chain_kernel_runs_the_elements_a_thread_the_host_counts() {
    let define = format!("#define CHAIN_RUN {CHAIN_RUN}u\n");
    assert!(
        crate::graph_engine::SOURCE.contains(&define),
        "graph.metal does not hold `{}`",
        define.trim_end()
    );
}

/// **Mutation.** `side_modes` reads `[1, 0]` as `SIDE_INNER`: the channel rows differ.
#[test]
fn the_load_reads_an_operand_as_the_engine_does() {
    // (result, a, b, the modes wanted)
    type Case = (
        &'static [u64],
        &'static [u64],
        &'static [u64],
        [Option<u32>; 2],
    );
    let cases: [Case; 12] = [
        (
            &[1, 16, 20, 20],
            &[1, 16, 20, 20],
            &[1, 16, 20, 20],
            [Some(SIDE_SAME); 2],
        ),
        (
            &[1, 16, 20, 20],
            &[1, 16, 20, 20],
            &[],
            [Some(SIDE_SAME), Some(SIDE_SCALAR)],
        ),
        (
            &[1, 16, 20, 20],
            &[1, 16, 20, 20],
            &[1],
            [Some(SIDE_SAME), Some(SIDE_SCALAR)],
        ),
        (
            &[1, 16, 20, 20],
            &[1, 16, 1, 1],
            &[1, 16, 20, 20],
            [Some(SIDE_CHANNEL), Some(SIDE_SAME)],
        ),
        (
            &[4, 16, 20, 20],
            &[4, 16, 20, 20],
            &[1, 16, 1, 1],
            [Some(SIDE_SAME), Some(SIDE_CHANNEL)],
        ),
        (
            &[16, 20, 20],
            &[16, 20, 20],
            &[16, 1, 1],
            [Some(SIDE_SAME), Some(SIDE_CHANNEL)],
        ),
        (
            &[1, 8400, 4],
            &[1, 8400, 4],
            &[4],
            [Some(SIDE_SAME), Some(SIDE_INNER)],
        ),
        (
            &[2, 8400, 4],
            &[2, 8400, 4],
            &[1, 8400, 4],
            [Some(SIDE_SAME), Some(SIDE_INNER)],
        ),
        (
            &[1, 8400, 4],
            &[1, 8400, 4],
            &[1, 8400, 1],
            [Some(SIDE_SAME), Some(SIDE_CHANNEL)],
        ),
        // a batch of one makes the channel operand of a rank-4 result two axes; a larger batch three
        (
            &[1, 1, 20, 20],
            &[1, 1, 20, 20],
            &[1, 1, 1, 1],
            [Some(SIDE_SAME), Some(SIDE_SCALAR)],
        ),
        // an operand that broadcasts on two separate axes is read by no mode
        (
            &[4, 16, 20, 20],
            &[4, 16, 20, 20],
            &[4, 1, 20, 1],
            [Some(SIDE_SAME), None],
        ),
        (
            &[4, 16, 20, 20],
            &[4, 1, 20, 20],
            &[1, 16, 1, 1],
            [None, Some(SIDE_CHANNEL)],
        ),
    ];
    for (out, a, b, wanted) in cases {
        let load = side_modes(out, a, b).expect("modes");
        assert_eq!(
            load,
            engine_modes(out, a, b),
            "{out:?} {a:?} {b:?}: the load and the engine"
        );
        assert_eq!(load, wanted, "{out:?} {a:?} {b:?}");
    }
    // every pair of shapes of a small grid: one answer
    let extents = [1_u64, 2, 3];
    let mut shapes: Vec<Vec<u64>> = vec![Vec::new()];
    for rank in 1..=4 {
        let mut next = vec![Vec::new()];
        for _ in 0..rank {
            next = next
                .into_iter()
                .flat_map(|shape: Vec<u64>| {
                    extents.iter().map(move |extent| {
                        let mut shape = shape.clone();
                        shape.push(*extent);
                        shape
                    })
                })
                .collect();
        }
        shapes.extend(next);
    }
    let mut checked = 0;
    for a in &shapes {
        for b in &shapes {
            let rank = a.len().max(b.len());
            let at = |shape: &[u64], axis: usize| {
                (axis + shape.len())
                    .checked_sub(rank)
                    .map_or(1, |own| shape[own])
            };
            let out: Option<Vec<u64>> = (0..rank)
                .map(|axis| match (at(a, axis), at(b, axis)) {
                    (x, y) if x == y => Some(x),
                    (1, y) => Some(y),
                    (x, 1) => Some(x),
                    _ => None,
                })
                .collect();
            let Some(out) = out else {
                continue;
            };
            assert_eq!(
                side_modes(&out, a, b).expect("modes"),
                engine_modes(&out, a, b),
                "{out:?} {a:?} {b:?}"
            );
            checked += 1;
        }
    }
    assert!(checked > 2000, "{checked} pairs");
}

/// The device check: a group's one dispatch gives the bits of its members one by one.
mod device {
    use super::super::*;
    use crate::device::MetalDevice;
    use crate::device_tests::DEVICE;
    use crate::graph_engine::{GROUP_THREADS, step_block, step_dispatch};
    use std::sync::PoisonError;

    /// Deterministic floats of magnitudes 0.05 to 4, both signs.
    fn fill(seed: u32, count: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let unit = (state >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0;
                let scale = [0.05_f32, 0.3, 1.0, 4.0][(state & 3) as usize];
                let value = unit * scale;
                if value.abs() < 1e-3 { 0.5 } else { value }
            })
            .collect()
    }

    fn bytes_of(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Where an operation takes an operand: the member before it, an earlier member, or the weights
    /// (byte offset, stride: 0 one value, 1 the result's elements), or a value a channel of the
    /// weights (byte offset), which the dispatch reads over the result's `[batch, channels, plane]`.
    #[derive(Clone, Copy)]
    enum From {
        Stream,
        Member(usize),
        Weights(u32, u32),
        Channel(u32),
    }

    /// One elementwise member: a unary code with its parameters, or a binary code with its operands.
    #[derive(Clone, Copy)]
    enum Spec {
        Unary(u32, [f32; 2]),
        Binary(u32, From, From),
    }

    /// The dispatch of member `index` (`spec`) of a result of `shape` (`[batch, channels, plane]`), the member before it at `stream` and member `j` at
    /// `home(j)`, writing `dst`; and its operands as the load names them (`stream_source` is the
    /// stream's: the member before, or the value an elementwise head reads).
    fn member<'e>(
        engine: &'e GraphEngine,
        shape: [u32; 3],
        spec: Spec,
        stream: (u32, u32),
        stream_source: GroupSource,
        home: &dyn Fn(usize) -> (u32, u32),
        dst: (u32, u32),
    ) -> (Step<'e>, Vec<GroupSource>) {
        let total: u32 = shape.iter().product();
        let mut words = [0_u32; WORDS];
        words[0] = dst.0;
        words[1] = dst.1;
        match spec {
            Spec::Unary(code, params) => {
                words[2] = stream.0;
                words[3] = stream.1;
                words[4] = total;
                words[5] = code;
                words[6] = params[0].to_bits();
                words[7] = params[1].to_bits();
                (
                    Step {
                        pipeline: &engine.unary,
                        words,
                        threads: total as usize,
                    },
                    vec![stream_source],
                )
            }
            Spec::Binary(code, a, b) => {
                let read = |from: From| match from {
                    From::Stream => ((stream.0, stream.1, 1), stream_source),
                    From::Member(j) => {
                        let (space, offset) = home(j);
                        ((space, offset, 1), GroupSource::Member(j))
                    }
                    // a weight's value number is its offset: only its being a value matters
                    From::Weights(offset, stride) => {
                        ((2, offset, stride), GroupSource::Value(1000 + offset))
                    }
                    From::Channel(offset) => ((2, offset, 1), GroupSource::Value(1000 + offset)),
                };
                let by_channel = [a, b].map(|from| matches!(from, From::Channel(_)));
                let ((a, a_source), (b, b_source)) = (read(a), read(b));
                words[2] = a.0;
                words[3] = a.1;
                words[4] = b.0;
                words[5] = b.1;
                words[6] = 1;
                words[7] = total;
                words[8] = code - 20;
                words[9] = total;
                words[17] = a.2;
                words[25] = b.2;
                if by_channel.contains(&true) {
                    // rank 3: an operand a channel steps along the channels alone, any other
                    // (one value an element) row-major
                    words[6] = 3;
                    words[9..12].copy_from_slice(&shape);
                    for (at, (stride, channel)) in
                        [(17, (a.2, by_channel[0])), (25, (b.2, by_channel[1]))]
                    {
                        let steps = if channel {
                            [0, 1, 0]
                        } else {
                            [shape[1] * shape[2], shape[2], 1].map(|step| step * stride)
                        };
                        words[at..at + 3].copy_from_slice(&steps);
                    }
                }
                words[44] = 1;
                (
                    Step {
                        pipeline: &engine.map,
                        words,
                        threads: total as usize,
                    },
                    vec![a_source, b_source],
                )
            }
        }
    }

    /// Runs `steps` in order over one set of buffers and answers the outputs' first `total` floats.
    fn execute(
        device: &MetalDevice,
        steps: Vec<Step<'_>>,
        arena_bytes: usize,
        weights: &[u8],
        inputs: &[u8],
        total: usize,
    ) -> Vec<u32> {
        let mut set = vec![
            device.allocate(arena_bytes.max(16)).expect("arena"),
            device.allocate(total * 4).expect("outputs"),
            device.allocate(weights.len().max(16)).expect("weights"),
            device.allocate(inputs.len().max(16)).expect("inputs"),
            device.allocate(16).expect("geometry"),
        ];
        set[0].as_bytes_mut().fill(0);
        set[1].as_bytes_mut().fill(0xa5);
        set[2].as_bytes_mut()[..weights.len()].copy_from_slice(weights);
        set[3].as_bytes_mut()[..inputs.len()].copy_from_slice(inputs);
        let mut batch = device.batch(&mut set).expect("batch");
        for step in steps {
            let block = step_block(&step.words);
            let groups = step.threads.div_ceil(GROUP_THREADS).max(1);
            let pipeline = step.pipeline;
            batch
                .encode(move |set| step_dispatch(set, pipeline, block, groups))
                .expect("encode");
        }
        batch.finish().expect("finish");
        set[1].as_bytes()[..total * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    }

    fn same_bits(a: &[u32], b: &[u32]) -> Option<usize> {
        a.iter().zip(b).position(|(x, y)| {
            x != y && !(f32::from_bits(*x).is_nan() && f32::from_bits(*y).is_nan())
        })
    }

    /// **Mutation.** `chain_values`' SiLU form takes the fast exponential: the four SiLU cases differ.
    /// **Mutation.** `group_step` writes a held operand as a memory read of its unstored home: the
    /// cases with a hold differ (and the dispatch reads past the arena).
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_group_gives_the_bits_of_its_members_one_by_one() {
        let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(device) = MetalDevice::open_default() else {
            eprintln!("SKIPPED: no Metal device");
            return;
        };
        let engine = match GraphEngine::new(&device, 0) {
            Ok(engine) => engine,
            Err(error) => {
                eprintln!("SKIPPED: the graph kernels did not compile on this device: {error:?}");
                return;
            }
        };
        const ADD: u32 = 21;
        const SUB: u32 = 22;
        const MUL: u32 = 23;
        const DIV: u32 = 24;
        // (n, c, h, w, m, cg, k, pad; n 0: no convolution, the members read c * h * w inputs), the
        // members after the head as (side0, side1, scalars) make them, and the label wanted.
        type Members = fn(u32, u32, u32) -> Vec<Spec>;
        fn fourteen(side0: u32, side1: u32, scalars: u32) -> Vec<Spec> {
            let scalar = |n: u32| From::Weights(scalars + 4 * n, 0);
            vec![
                Spec::Binary(ADD, From::Stream, From::Weights(side0, 1)),
                Spec::Binary(MUL, From::Stream, scalar(0)),
                Spec::Unary(1, [0.0, 0.0]),
                Spec::Binary(SUB, From::Weights(side1, 1), From::Stream),
                Spec::Unary(3, [1.0 / 6.0, 0.5]),
                Spec::Binary(DIV, From::Stream, scalar(1)),
                Spec::Unary(2, [0.0, 0.0]),
                Spec::Unary(7, [0.0, 0.0]),
                Spec::Binary(MUL, From::Stream, From::Weights(side0, 1)),
                Spec::Unary(6, [0.0, 0.0]),
                Spec::Binary(ADD, scalar(2), From::Stream),
                Spec::Unary(12, [0.0, 0.0]),
                Spec::Binary(MUL, scalar(3), From::Stream),
                Spec::Unary(5, [0.0, 0.0]),
            ]
        }
        let eight: Members = |side0, side1, scalars| {
            let mut all = fourteen(side0, side1, scalars);
            all.truncate(8);
            all
        };
        // SiLU on the convolution's output (the head held), then a hard swish of a sum (a second
        // value held once the first has no reader): members 0 the convolution, 1.. the operations.
        let held_after_a_convolution: Members = |_, _, scalars| {
            vec![
                Spec::Unary(2, [0.0, 0.0]),
                Spec::Binary(MUL, From::Member(0), From::Stream),
                Spec::Binary(ADD, From::Stream, From::Weights(scalars, 0)),
                Spec::Unary(3, [1.0 / 6.0, 0.5]),
                Spec::Binary(MUL, From::Stream, From::Member(3)),
            ]
        };
        // a SiLU alone on the convolution's output: the form the chain runs with no operation decoded,
        // the product's operands in either order
        let silu: Members = |_, _, _| {
            vec![
                Spec::Unary(2, [0.0, 0.0]),
                Spec::Binary(MUL, From::Member(0), From::Stream),
            ]
        };
        let silu_stream_first: Members = |_, _, _| {
            vec![
                Spec::Unary(2, [0.0, 0.0]),
                Spec::Binary(MUL, From::Stream, From::Member(0)),
            ]
        };
        // the same without a convolution: member 0 is the first operation
        let held_in_a_chain: Members = |side0, _, _| {
            vec![
                Spec::Binary(ADD, From::Stream, From::Weights(side0, 1)),
                Spec::Unary(3, [1.0 / 6.0, 0.5]),
                Spec::Binary(MUL, From::Member(0), From::Stream),
                Spec::Unary(7, [0.0, 0.0]),
                Spec::Binary(SUB, From::Member(2), From::Stream),
            ]
        };
        // every binary form with the stream on either side, over inputs that hold NaNs of their own
        // payloads (the stream's, each side's, and elements where two or all three are NaN): the
        // operand order decides which payload a product of two NaNs carries, so this case is
        // compared bit for bit, NaNs included (each form reads the side the member before it did not, so
        // where both sides are NaN its two operands hold different payloads)
        let nan_forms: Members = |side0, side1, _| {
            vec![
                Spec::Binary(ADD, From::Stream, From::Weights(side0, 1)),
                Spec::Binary(ADD, From::Weights(side1, 1), From::Stream),
                Spec::Binary(SUB, From::Stream, From::Weights(side0, 1)),
                Spec::Binary(SUB, From::Weights(side0, 1), From::Stream),
                Spec::Binary(MUL, From::Stream, From::Weights(side1, 1)),
                Spec::Binary(MUL, From::Weights(side1, 1), From::Stream),
                Spec::Binary(DIV, From::Stream, From::Weights(side0, 1)),
                Spec::Binary(DIV, From::Weights(side0, 1), From::Stream),
            ]
        };
        const NAN_CASE: usize = 10;
        // operands a channel on both sides of the stream, and one an element between them
        let by_channel: Members = |side0, side1, _| {
            vec![
                Spec::Binary(MUL, From::Stream, From::Channel(side0)),
                Spec::Binary(ADD, From::Weights(side1, 1), From::Stream),
                Spec::Binary(SUB, From::Channel(side1), From::Stream),
            ]
        };
        let cases: [([usize; 8], Members, (bool, usize)); 16] = [
            ([0, 1, 40, 160, 0, 0, 0, 0], fourteen, (false, 14)),
            ([1, 16, 20, 20, 16, 1, 3, 1], eight, (true, 8)),
            ([1, 32, 16, 16, 64, 32, 1, 0], eight, (true, 8)),
            (
                [1, 16, 20, 20, 16, 1, 3, 1],
                held_after_a_convolution,
                (true, 5),
            ),
            (
                [1, 8, 40, 48, 8, 8, 3, 1],
                held_after_a_convolution,
                (true, 5),
            ),
            ([0, 1, 40, 160, 0, 0, 0, 0], held_in_a_chain, (false, 5)),
            // the SiLU behind a pointwise product and two register tiles (behind a 3x3 on the matrix
            // units, which reads a load's tap weights, the served graphs' control holds it)
            ([1, 32, 16, 16, 64, 32, 1, 0], silu, (true, 2)),
            ([1, 32, 16, 16, 64, 32, 1, 0], silu_stream_first, (true, 2)),
            ([1, 16, 20, 20, 16, 1, 3, 1], silu, (true, 2)),
            ([1, 8, 40, 48, 8, 8, 3, 1], silu_stream_first, (true, 2)),
            ([0, 1, 40, 160, 0, 0, 0, 0], nan_forms, (false, 8)),
            // behind the row product (a plane of one position): eight operations, a value held
            // back, the SiLU
            // (in a batch, so an element's place is not its channel)
            ([3, 37, 1, 1, 5, 37, 1, 0], eight, (true, 8)),
            ([3, 37, 1, 1, 5, 37, 1, 0], by_channel, (true, 3)),
            // and the same operands behind the register tiles
            ([2, 8, 6, 5, 8, 8, 3, 1], by_channel, (true, 3)),
            (
                [1, 48, 1, 1, 1152, 48, 1, 0],
                held_after_a_convolution,
                (true, 5),
            ),
            ([1, 1152, 1, 1, 48, 1152, 1, 0], silu, (true, 2)),
        ];
        let mut fixed_runs = 0;
        for (index, ([n, c, h, wd, m, cg, k, pad], members, wanted)) in
            cases.into_iter().enumerate()
        {
            let has_convolution = n != 0;
            let shape = if has_convolution {
                [
                    n,
                    m,
                    (h + 2 * pad - k.max(1) + 1) * (wd + 2 * pad - k.max(1) + 1),
                ]
            } else {
                [1, c, h * wd]
            }
            .map(|extent| extent as u32);
            let (ho, wo) = (h + 2 * pad - k.max(1) + 1, wd + 2 * pad - k.max(1) + 1);
            let total = if has_convolution {
                n * m * ho * wo
            } else {
                c * h * wd
            };
            let mut inputs_f = fill(
                10 + index as u32,
                if has_convolution {
                    n * c * h * wd
                } else {
                    total
                },
            );
            let filter = fill(20 + index as u32, m * cg * k * k);
            let mut weights_f = filter.clone();
            let bias_at = weights_f.len();
            weights_f.extend(fill(30 + index as u32, m));
            let side0 = weights_f.len();
            weights_f.extend(fill(40 + index as u32, total));
            let side1 = weights_f.len();
            weights_f.extend(fill(50 + index as u32, total));
            let scalars = weights_f.len();
            weights_f.extend([1.25_f32, -0.375, 0.625, -2.5]);
            if index == NAN_CASE {
                for at in 0..total {
                    if at % 7 == 3 {
                        inputs_f[at] = f32::from_bits(0x7fc0_0123);
                    }
                    if at % 5 == 2 {
                        weights_f[side0 + at] = f32::from_bits(0xffc0_0456);
                    }
                    if at % 3 == 1 {
                        weights_f[side1 + at] = f32::from_bits(0x7fc0_0789);
                    }
                }
            }
            let specs = members((side0 * 4) as u32, (side1 * 4) as u32, (scalars * 4) as u32);
            let first = usize::from(has_convolution);
            let count = first + specs.len();
            // The members' dispatches: every result in a slot of its own (`stored`), or only the
            // last one stored and the rest named unstored, as a group's members are made.
            let build = |stored: bool| {
                let home = |j: usize| -> (u32, u32) {
                    if j + 1 == count {
                        (1, 0)
                    } else if stored {
                        (0, (j * total * 4) as u32)
                    } else {
                        (0, UNSTORED)
                    }
                };
                let mut made: Vec<(Step<'_>, Vec<GroupSource>)> = Vec::new();
                if has_convolution {
                    let mut words = [0_u32; WORDS];
                    for (at, v) in [
                        (9, n),
                        (10, c),
                        (11, h),
                        (12, wd),
                        (13, m),
                        (14, cg),
                        (15, k),
                        (16, k),
                        (17, ho),
                        (18, wo),
                        (19, 1),
                        (20, 1),
                        (21, pad),
                        (22, pad),
                        (23, 1),
                        (24, 1),
                        (25, m / (c / cg)),
                        (26, total),
                    ] {
                        words[at] = v as u32;
                    }
                    (words[0], words[1]) = home(0);
                    words[2] = 3;
                    words[4] = 2;
                    words[6] = 2;
                    words[7] = (bias_at * 4) as u32;
                    words[8] = 1;
                    let step = engine.conv_step(words).expect("a convolution step");
                    assert!(
                        engine.chained(step.pipeline).is_some(),
                        "case {index}: no epilogue kernel"
                    );
                    made.push((
                        step,
                        vec![
                            GroupSource::Value(0),
                            GroupSource::Value(1),
                            GroupSource::Value(2),
                        ],
                    ));
                }
                for (at, spec) in specs.iter().enumerate() {
                    let own = first + at;
                    let (stream, source) = match own.checked_sub(1) {
                        Some(before) => (home(before), GroupSource::Member(before)),
                        None => ((3, 0), GroupSource::Value(0)),
                    };
                    made.push(member(
                        &engine,
                        shape,
                        *spec,
                        stream,
                        source,
                        &home,
                        home(own),
                    ));
                }
                made
            };
            let arena_bytes = count * total * 4;
            let weights = bytes_of(&weights_f);
            let inputs = bytes_of(&inputs_f);
            let plain: Vec<Step<'_>> = build(true).into_iter().map(|(step, _)| step).collect();
            let plain = execute(&device, plain, arena_bytes, &weights, &inputs, total);
            let made = build(false);
            let with: Vec<(Step<'_>, &[GroupSource])> = made
                .iter()
                .map(|(step, operands)| {
                    (
                        Step {
                            pipeline: step.pipeline,
                            words: step.words,
                            threads: step.threads,
                        },
                        operands.as_slice(),
                    )
                })
                .collect();
            let group = group_step(&engine, &with, None)
                .unwrap_or_else(|| panic!("case {index}: the chain kernels refuse the group"));
            // the same group on the pipeline built for its chain, where the backend's row builds one
            // (the chain as its kernel's constants): the same bits
            let chains = std::cell::RefCell::new(Vec::new());
            let _ = group_step(&engine, &with, Some(&chains));
            let chains = chains.into_inner();
            let measured =
                has_convolution && super::chain_runs_on_its_own_pipeline(specs.len(), true);
            assert_eq!(chains.len(), usize::from(measured), "case {index}");
            if measured {
                engine.build_chains(&device, chains);
                let fixed = group_step(&engine, &with, None).expect("the group again");
                assert!(
                    !std::ptr::eq(fixed.step.pipeline, group.step.pipeline),
                    "case {index}: the group runs on its own pipeline"
                );
                let got = execute(&device, vec![fixed.step], 16, &weights, &inputs, total);
                assert_eq!(
                    plain, got,
                    "case {index}: the pipeline built for the chain differs from the members one by one"
                );
                fixed_runs += 1;
            }
            assert_eq!((group.epilogue, group.operations), wanted, "case {index}");
            // one dispatch, in an arena too small for any intermediate: nothing of them is stored
            let got = execute(&device, vec![group.step], 16, &weights, &inputs, total);
            assert!(
                same_bits(&plain, &got).is_none(),
                "case {index}: the group differs from its members one by one at {:?}",
                same_bits(&plain, &got).map(|at| (at, plain[at], got[at]))
            );
            if index == NAN_CASE {
                assert_eq!(
                    plain, got,
                    "the NaN case: a group's NaN is not its members' NaN, bit for bit"
                );
                // 52: all three are NaN; 2: side 0 alone; 1: side 1 alone; 3: the stream alone
                eprintln!(
                    "graph groups: NaN payloads out, all three in {:08x}, side 0 alone {:08x}, side 1 alone {:08x}, the stream alone {:08x}",
                    got[52], got[2], got[1], got[3]
                );
            }
            // one member more than the kernels hold is no group
            if specs.len() == if has_convolution { 8 } else { 14 } {
                let mut longer = build(false);
                let before = longer.len() - 1;
                let (space, offset) = (0, UNSTORED);
                longer[before].0.words[0] = space;
                longer[before].0.words[1] = offset;
                longer.push(member(
                    &engine,
                    shape,
                    Spec::Unary(1, [0.0, 0.0]),
                    (space, offset),
                    GroupSource::Member(before),
                    &|_| (0, UNSTORED),
                    (1, 0),
                ));
                let with: Vec<(Step<'_>, &[GroupSource])> = longer
                    .iter()
                    .map(|(step, operands)| {
                        (
                            Step {
                                pipeline: step.pipeline,
                                words: step.words,
                                threads: step.threads,
                            },
                            operands.as_slice(),
                        )
                    })
                    .collect();
                assert!(
                    group_step(&engine, &with, None).is_none(),
                    "case {index}: past the limit"
                );
            }
        }
        assert!(
            fixed_runs >= 6,
            "{fixed_runs} groups ran on their own pipelines"
        );
        eprintln!(
            "graph groups: a chain of 14, two convolutions with epilogues of 8, three groups with held values, four SiLU epilogues, the binary forms over NaNs, and behind the row product of a plane of one position an epilogue of 8 and one of operands a channel in a batch of three, a held value and a SiLU (operands a channel behind the register tiles too) give the bits of their members one by one, and so do the epilogues of at most four operations on the pipelines built for their chains"
        );
    }
}
