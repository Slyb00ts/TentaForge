// =============================================================================
// File: graph_pad_tests.rs
// Description: A Pad before a Conv read as the Conv's padding on the Metal graph engine (ADR-0045 amendment of 2026-11-30, a Pad is its Conv's padding): which Pads of a written graph the load folds, the rule that keeps a folded Conv off the matrix units, and on the device the folded list against the list with every Pad a dispatch, byte for byte, infinite weights in the padding among them.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_pad -- --include-ignored --nocapture --test-threads=1
// =============================================================================

use crate::graph_device_tests::{floats, signed, with_session};
use crate::graph_engine::{WORDS, conv_on_the_matrix_units, conv_strided_on_the_matrix_units};
use crate::graph_host::{filter_on_the_matrix_units, plan_graph_list};
use crate::graph_ops_tests::{
    floats_init, int_attribute, int64s, ints_attribute, model, node, string_attribute, value_info,
    weights,
};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
use tenta_schedule::graph::{
    APPLE_GRAPH_BACKEND_ID, FusedStep, GraphOp, admit, backend_realizations, fuse_views,
};
use tenta_serving::graph::HostTensor;

/// The Pads of [`pad_document`], and how many of them a load folds.
const PADS: usize = 11;
const FOLDED: usize = 7;

/// **A graph of Pads before Convs**, one input `[1, 8, 24, 24]`, eight branches joined along the
/// channels into `y` `[1, 74, 12, 12]`:
///
/// - one on every side into a 3x3 Conv `8 → 6`, then one below and on the right into a 3x3 Conv of
///   stride two with a bias, whose output channel 5 holds an infinite weight at its last tap (on
///   the padding along the bottom and the right);
/// - one below and on the right into a 3x3 depthwise Conv of stride two, two on every side into a
///   5x5 depthwise Conv, then two above and one on the right into a 3x3 depthwise Conv that pads
///   one on the left itself, whose channel 1 holds an infinite weight at its first tap;
/// - one on every side **by 0.5** into a 3x3 Conv of stride two: no Conv's padding;
/// - one on every side **by its border** into a 3x3 Conv of stride two: no kernel clamps its reads;
/// - one below and on the right into a 3x3 Conv `8 → 16` of stride two, a Conv of the matrix
///   units, which skip a padding row: it keeps its Pad;
/// - one below and on the right into a 1x1 Conv: it keeps its Pad;
/// - the plane as one row `[1, 8, 576]`, two at each end into a depthwise Conv of five taps;
/// - the same row, two at each end into a Conv `8 → 16` of five taps, the 1-D tap product, whose
///   output channel 3 holds an infinite weight at its first tap.
///
/// Eleven Pads, seven of them a Conv's padding.
fn pad_document() -> Vec<u8> {
    let conv = |kernel: [i64; 2], own: [i64; 4], stride: i64, group: i64| {
        vec![
            ints_attribute("kernel_shape", &kernel),
            ints_attribute("pads", &own),
            ints_attribute("strides", &[stride, stride]),
            int_attribute("group", group),
        ]
    };
    let pool = |kernel: i64| {
        vec![
            ints_attribute("kernel_shape", &[kernel, kernel]),
            ints_attribute("strides", &[2, 2]),
        ]
    };
    let with_infinity = |mut values: Vec<f32>, at: usize| {
        values[at] = f32::INFINITY;
        values
    };
    let nodes = vec![
        node("Pad", &["x", "every"], &["ap"], &[]),
        node("Conv", &["ap", "w0"], &["a0"], &conv([3, 3], [0; 4], 1, 1)),
        node("Pad", &["a0", "after"], &["a0p"], &[]),
        node(
            "Conv",
            &["a0p", "w1", "b1"],
            &["a"],
            &conv([3, 3], [0; 4], 2, 1),
        ),
        node("Pad", &["x", "after"], &["bp"], &[]),
        node("Conv", &["bp", "wd3"], &["b0"], &conv([3, 3], [0; 4], 2, 8)),
        node("Pad", &["b0", "two"], &["b0p"], &[]),
        node(
            "Conv",
            &["b0p", "wd5"],
            &["b1v"],
            &conv([5, 5], [0; 4], 1, 8),
        ),
        node("Pad", &["b1v", "corner"], &["b1p"], &[]),
        node(
            "Conv",
            &["b1p", "wd6"],
            &["b"],
            &conv([3, 3], [0, 1, 0, 0], 1, 8),
        ),
        node("Pad", &["x", "every", "half"], &["cp"], &[]),
        node("Conv", &["cp", "w2"], &["c"], &conv([3, 3], [0; 4], 2, 1)),
        node(
            "Pad",
            &["x", "every"],
            &["dp"],
            &[string_attribute("mode", "edge")],
        ),
        node("Conv", &["dp", "w3"], &["d"], &conv([3, 3], [0; 4], 2, 1)),
        node("Pad", &["x", "after"], &["ep"], &[]),
        node("Conv", &["ep", "w4"], &["e"], &conv([3, 3], [0; 4], 2, 1)),
        node("Pad", &["x", "after"], &["fp"], &[]),
        node("Conv", &["fp", "w5"], &["f0"], &conv([1, 1], [0; 4], 1, 1)),
        node("MaxPool", &["f0"], &["f"], &pool(3)),
        node("Reshape", &["x", "row"], &["g0"], &[]),
        node("Pad", &["g0", "ends"], &["g0p"], &[]),
        node("Unsqueeze", &["g0p", "second"], &["g1"], &[]),
        node("Conv", &["g1", "wt"], &["g2"], &conv([1, 5], [0; 4], 1, 8)),
        node("Reshape", &["g2", "plane"], &["g3"], &[]),
        node("MaxPool", &["g3"], &["g"], &pool(2)),
        node("Pad", &["g0", "ends"], &["h0p"], &[]),
        node("Unsqueeze", &["h0p", "second"], &["h1"], &[]),
        node("Conv", &["h1", "wu"], &["h2"], &conv([1, 5], [0; 4], 1, 1)),
        node("Reshape", &["h2", "wide"], &["h3"], &[]),
        node("MaxPool", &["h3"], &["h"], &pool(2)),
        node(
            "Concat",
            &["a", "b", "c", "d", "e", "f", "g", "h"],
            &["y"],
            &[int_attribute("axis", 1)],
        ),
    ];
    let initializers = vec![
        // a Pad's amounts: the front of every axis, then its back
        int64s("every", &[0, 0, 1, 1, 0, 0, 1, 1]),
        int64s("after", &[0, 0, 0, 0, 0, 0, 1, 1]),
        int64s("two", &[0, 0, 2, 2, 0, 0, 2, 2]),
        int64s("corner", &[0, 0, 2, 0, 0, 0, 0, 1]),
        int64s("ends", &[0, 0, 2, 0, 0, 2]),
        int64s("row", &[1, 8, 576]),
        int64s("plane", &[1, 8, 24, 24]),
        int64s("wide", &[1, 16, 24, 24]),
        int64s("second", &[2]),
        floats_init("half", &[], &[0.5]),
        floats_init("w0", &[6, 8, 3, 3], &weights(11, 432)),
        floats_init(
            "w1",
            &[6, 6, 3, 3],
            &with_infinity(weights(12, 324), 5 * 54 + 8),
        ),
        floats_init("b1", &[6], &weights(13, 6)),
        floats_init("wd3", &[8, 1, 3, 3], &weights(14, 72)),
        floats_init("wd5", &[8, 1, 5, 5], &weights(15, 200)),
        floats_init("wd6", &[8, 1, 3, 3], &with_infinity(weights(16, 72), 9)),
        floats_init("w2", &[6, 8, 3, 3], &weights(17, 432)),
        floats_init("w3", &[6, 8, 3, 3], &weights(18, 432)),
        floats_init("w4", &[16, 8, 3, 3], &weights(19, 1152)),
        floats_init("w5", &[8, 8, 1, 1], &weights(20, 64)),
        floats_init("wt", &[8, 1, 1, 5], &weights(21, 40)),
        floats_init(
            "wu",
            &[16, 8, 1, 5],
            &with_infinity(weights(22, 640), 3 * 40),
        ),
    ];
    model(
        &nodes,
        &initializers,
        &[value_info("x", &[1, 8, 24, 24])],
        &value_info("y", &[1, 74, 12, 12]),
        13,
    )
}

fn pad_steps(program: &tenta_schedule::graph::GraphProgram, steps: &[FusedStep]) -> usize {
    steps
        .iter()
        .filter(|step| match step {
            FusedStep::Node { node, .. } => {
                matches!(program.nodes[*node].op, GraphOp::Pad { .. })
            }
            FusedStep::PortCopy { .. } => false,
        })
        .count()
}

/// **A load folds the Pads its Conv kernels read as padding, and no other** (`plan_graph_list`
/// over the shared `fold_pads`, `graph_host::conv_takes_a_pad`): seven of [`pad_document`]'s eleven
/// go, each Conv that took one reads the Pad's input and runs with the amounts side by side, and
/// the plan is no larger than the plan with every Pad a dispatch.
///
/// **Mutations.** `conv_takes_a_pad` answers for a Conv of the matrix units too: eight go.
/// `conv_takes_a_pad` answers for a border: eight go. `plan_graph_list` keeps the Conv's read
/// (`*input = fold.source` left out): a folded Conv still reads its Pad's result.
#[test]
fn a_load_folds_the_pads_its_conv_kernels_read() {
    let document = pad_document();
    let mut construction =
        prepare_onnx_graph(&document, Vec::new(), &OnnxGraphAllowance::DEFAULT).expect("prepared");
    build_onnx_graph(&mut construction).expect("built");
    let artifact = construction.result().expect("the artifact");
    let (head, _) = tenta_execution_artifact::decode_onnx_graph_head(
        artifact.head(),
        artifact.profile(),
        &tenta_execution_artifact::OnnxGraphParseLimits::FIXED,
    )
    .expect("the head decodes");
    let program = admit(
        artifact.profile().version,
        &head,
        &backend_realizations(APPLE_GRAPH_BACKEND_ID),
        1,
    )
    .expect("admitted");
    let mut unfolded = fuse_views(&program).expect("fused");
    let mut folded = unfolded.clone();
    let (_, _, none) = plan_graph_list(&program, &mut unfolded, false, true, true);
    let (_, _, pads) = plan_graph_list(&program, &mut folded, true, true, true);
    assert!(none.is_empty());
    assert_eq!(pad_steps(&program, &unfolded.steps), PADS);
    assert_eq!(pad_steps(&program, &folded.steps), PADS - FOLDED);
    assert_eq!(folded.steps.len() + FOLDED, unfolded.steps.len());
    assert!(folded.arena.arena_bytes_per_seat <= unfolded.arena.arena_bytes_per_seat);
    // each folded Conv, by its filter's name in the document's order: the padding it runs with
    let mut amounts: Vec<[u64; 4]> = pads.iter().map(|(_, pads)| *pads).collect();
    amounts.sort_unstable();
    let mut want = vec![
        [1, 1, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [2, 2, 2, 2],
        [2, 1, 0, 1],
        [0, 2, 0, 2],
        [0, 2, 0, 2],
    ];
    want.sort_unstable();
    assert_eq!(amounts, want);
    assert!(pads.windows(2).all(|pair| pair[0].0 < pair[1].0));
    for (node, _) in &pads {
        let reads = folded
            .steps
            .iter()
            .find_map(|step| match step {
                FusedStep::Node {
                    node: of, reads, ..
                } if of == node => Some(reads),
                _ => None,
            })
            .expect("the folded Conv runs");
        let read_from_a_pad = program
            .nodes
            .iter()
            .any(|n| matches!(n.op, GraphOp::Pad { .. }) && n.result == reads[0]);
        assert!(!read_from_a_pad, "node {node} still reads its Pad's result");
    }
}

/// **A Conv a load folds a Pad into runs on no matrix-unit kernel at any extent**: the load's
/// word (`filter_on_the_matrix_units`, what `conv_takes_a_pad` refuses by) covers the run's two
/// rules. Every Conv shape of a sweep whose filter the load's word refuses is refused by
/// `conv_on_the_matrix_units` and `conv_strided_on_the_matrix_units` at every extent and padding,
/// so its kernel is the register tiles' (or the 1-D tap product's), which take a padding tap's
/// product.
///
/// **Mutation.** `filter_on_the_matrix_units` asks for 32 output channels: a 3x3 Conv `8 → 16`
/// is folded and runs on the matrix units.
#[test]
fn a_conv_that_takes_a_pad_runs_on_no_matrix_unit_kernel() {
    let mut judged = 0;
    for kernel in [3_u32, 5] {
        for (c, group) in [
            (3_u32, 1_u32),
            (8, 1),
            (16, 1),
            (24, 1),
            (17, 1),
            (8, 8),
            (16, 2),
        ] {
            for m in [8_u32, 16, 32] {
                for stride in [1_u32, 2] {
                    for dilation in [1_u32, 2] {
                        if !m.is_multiple_of(group) {
                            continue;
                        }
                        let cg = c / group;
                        let taken = !filter_on_the_matrix_units(
                            u64::from(group),
                            [m, cg, kernel, kernel].map(u64::from),
                            &[u64::from(stride); 2],
                            &[u64::from(dilation); 2],
                        );
                        if !taken {
                            continue;
                        }
                        for extent in [8_u32, 16, 40, 64] {
                            for pad in [0_u32, 1, 2] {
                                let out = (extent + 2 * pad)
                                    .saturating_sub(dilation * (kernel - 1) + 1)
                                    / stride
                                    + 1;
                                let mut words = [0_u32; WORDS];
                                // the filter is a weight of the load
                                words[4] = 2;
                                for (slot, value) in [
                                    (9, 1),
                                    (10, c),
                                    (11, extent),
                                    (12, extent),
                                    (13, m),
                                    (14, cg),
                                    (15, kernel),
                                    (16, kernel),
                                    (17, out),
                                    (18, out),
                                    (19, stride),
                                    (20, stride),
                                    (21, pad),
                                    (22, pad),
                                    (23, dilation),
                                    (24, dilation),
                                    (25, m / group),
                                ] {
                                    words[slot] = value;
                                }
                                assert!(
                                    !conv_on_the_matrix_units(&words)
                                        && !conv_strided_on_the_matrix_units(&words),
                                    "a {kernel}x{kernel} Conv {c} > {m} of {group} groups at stride \
                                     {stride}, dilation {dilation}, extent {extent}, padding {pad}"
                                );
                                judged += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(judged > 500, "{judged} shapes judged");
    // and the load's word does refuse what the run's rules take
    assert!(filter_on_the_matrix_units(
        1,
        [16, 8, 3, 3],
        &[1, 1],
        &[1, 1]
    ));
    assert!(filter_on_the_matrix_units(
        1,
        [16, 8, 3, 3],
        &[2, 2],
        &[1, 1]
    ));
    assert!(filter_on_the_matrix_units(
        1,
        [16, 17, 3, 3],
        &[1, 1],
        &[1, 1]
    ));
}

/// **A Pad read as its Conv's padding answers the Pad's bytes on the device** (the ADR-0045
/// amendment of 2026-11-30, a Pad is its Conv's padding). [`pad_document`] is loaded with every
/// Pad a dispatch, then with the Pads the planner folds, and answers two inputs each: every
/// output byte is equal. The register tiles and the tap product read a padding position as `+0.0`
/// and take its product like any other tap, so the three infinite weights on the padding give the
/// NaNs the Pad's zeros gave. The folded load runs two dispatches fewer for each Pad that goes
/// (its fill and its copy) and its promise closes at its seal.
///
/// **Mutations.** The engine runs a folded Conv with the padding its node states (`folded` not
/// read): the outputs differ. `plan_graph_list` names the amounts `[left, top, right, bottom]`:
/// the Conv padded two above and one on the right answers other bytes.
#[test]
#[ignore = "runs a written graph on the Metal device through the plugin words"]
fn a_pad_read_as_its_convs_padding_answers_the_pads_bytes() {
    struct Folding;
    impl Drop for Folding {
        fn drop(&mut self) {
            crate::executor::graph_words::fold_pads_at_loads(true);
        }
    }
    let document = pad_document();
    let dims = [1_u64, 8, 24, 24];
    with_session(|session, source, _charges| {
        let _restore = Folding;
        let inputs: Vec<HostTensor> = [9300_u64, 9313]
            .iter()
            .map(|seed| HostTensor {
                dtype: tenta_reference::onnx::DTYPE_F32,
                bytes: signed(*seed, dims.iter().product::<u64>() as usize),
                dims: dims.to_vec(),
            })
            .collect();
        let mut answers = Vec::new();
        let mut dispatches = [0_usize; 2];
        for (k, folding) in [false, true].into_iter().enumerate() {
            crate::executor::graph_words::fold_pads_at_loads(folding);
            let graph = session
                .load_onnx(source, &document, Vec::new(), 1, 1)
                .unwrap_or_else(|f| panic!("{:?}", f.cause));
            assert_eq!(
                crate::executor::graph_words::seal_promise_left(),
                0,
                "the load's promise closes at its seal (folding {folding})"
            );
            let bytes: Vec<Vec<u8>> = inputs
                .iter()
                .map(|input| {
                    session
                        .run_many_on(source, &graph, 0, &[(&[input.view(0)], None)])
                        .unwrap_or_else(|r| panic!("{r:?}"))
                        .remove(0)
                        .outputs
                        .remove(0)
                        .bytes
                })
                .collect();
            dispatches[k] = crate::graph_engine::LAST_LIST_DISPATCHES
                .load(std::sync::atomic::Ordering::Relaxed);
            session
                .release(source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
            answers.push(bytes);
        }
        assert_eq!(
            dispatches[1] + 2 * FOLDED,
            dispatches[0],
            "the folded list's dispatches"
        );
        assert!(
            answers[0][0] != answers[0][1],
            "the two inputs answer differently"
        );
        // the infinite weights met the padding, and most of the output is numbers
        let values = floats(&answers[0][0]);
        let nans = values.iter().filter(|v| v.is_nan()).count();
        assert!(
            nans > 0 && nans < values.len() / 4,
            "{nans} NaNs of {} values",
            values.len()
        );
        assert!(
            answers[0] == answers[1],
            "the folded list's bytes differ from the list with every Pad a dispatch"
        );
        eprintln!(
            "pads: {} -> {} dispatches, {nans} NaNs of {} values, bytes equal",
            dispatches[0],
            dispatches[1],
            values.len()
        );
    });
}
