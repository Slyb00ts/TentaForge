// =============================================================================
// File: folded_pads.rs
// Description: `fold_pads`, device-free: which Pads of a backend's list are the padding of the Conv
//              behind them, by the planner's one rule, and that the list without them is planned so
//              a Conv never writes the input it now reads (the ADR-0045 amendment of 2026-11-30, a
//              Pad is its Conv's padding).
// Example: cargo test -p tenta-schedule --test folded_pads
// =============================================================================

use std::collections::BTreeMap;
use tenta_schedule::graph::{
    ArenaPlan, Dim, GraphNode, GraphOp, GraphProgram, NodeStep, PadFold, PadFolding, PlacedCopy,
    PlacedStep, ValueLocation, fold_pads, plan_stated_steps,
};

/// A program of `f32` values with these dimensions and these nodes: value 0 an input port, the last
/// value the one output port, the others arena values, each at its own bytes.
fn program_of(dims: &[&[u64]], nodes: Vec<GraphNode>) -> (GraphProgram, ArenaPlan) {
    let program = GraphProgram {
        input_count: 1,
        weight_count: 0,
        // 66 is the `f32` tensor dtype code
        dtypes: vec![66; dims.len()],
        dims: dims
            .iter()
            .map(|dims| dims.iter().map(|dim| Dim::Static(*dim)).collect())
            .collect(),
        expressions: Vec::new(),
        nodes,
        outputs: vec![(dims.len() - 1) as u32],
        input_symbols: vec![vec![0; dims[0].len()]],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let mut at = 0_u64;
    let locations = (0..dims.len())
        .map(|value| {
            if value == 0 {
                ValueLocation::Input(0)
            } else if value + 1 == dims.len() {
                ValueLocation::Output(0)
            } else {
                let place = ValueLocation::Arena(at);
                at += (dims[value].iter().product::<u64>() * 4).next_multiple_of(64);
                place
            }
        })
        .collect();
    let before = ArenaPlan {
        arena_bytes_per_seat: at,
        steps: 0,
        locations,
        copies: Vec::new(),
    };
    (program, before)
}

/// A Pad by `+0.0` (or by its border) of `x` into `result`, `pads` as the operator has them.
fn pad(x: u32, result: u32, pads: &[u64], edge: bool) -> GraphNode {
    GraphNode {
        op: GraphOp::Pad {
            pads: pads.to_vec(),
            edge,
            value: 0,
        },
        dtype: 66,
        operands: vec![x],
        result,
    }
}

/// A 3x3 Conv of `x` into `result` with this padding of its own.
fn conv(x: u32, result: u32, pads: [u64; 4]) -> GraphNode {
    GraphNode {
        op: GraphOp::Conv {
            group: 1,
            kernel: [3, 3],
            pads,
            strides: [1, 1],
            dilations: [1, 1],
        },
        dtype: 66,
        operands: vec![x],
        result,
    }
}

/// Any other operation of `operands` into `result`.
fn other(operands: &[u32], result: u32) -> GraphNode {
    GraphNode {
        op: GraphOp::Identity,
        dtype: 66,
        operands: operands.to_vec(),
        result,
    }
}

/// The list a backend runs for the program one dispatch a node: each reads its node's operands and
/// writes its result, the last one to the port.
fn list_of(program: &GraphProgram) -> Vec<NodeStep> {
    program
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| NodeStep {
            step: PlacedStep {
                reads: node.operands.clone(),
                write: (index + 1 < program.nodes.len()).then_some(node.result),
                copy: PlacedCopy::None,
                stored_width: None,
            },
            node: Some(index),
            part: None,
        })
        .collect()
}

/// The plan of the list one dispatch a step: the tight plan a backend holds before it folds.
fn tight(program: &GraphProgram, loose: &ArenaPlan, steps: &[NodeStep]) -> ArenaPlan {
    let stated: Vec<PlacedStep> = steps.iter().map(|step| step.step.clone()).collect();
    plan_stated_steps(program, loose, &BTreeMap::new(), &stated)
        .unwrap()
        .unwrap()
}

fn folds(program: &GraphProgram, loose: &ArenaPlan, views: &BTreeMap<u32, u32>) -> PadFolding {
    let steps = list_of(program);
    let stated: Vec<PlacedStep> = steps.iter().map(|step| step.step.clone()).collect();
    let before = plan_stated_steps(program, loose, views, &stated)
        .unwrap()
        .unwrap();
    fold_pads(program, &before, views, &steps, |_| true).unwrap()
}

const PLANE: &[u64] = &[1, 4, 8, 8];

/// **A Pad of the plane by `+0.0` is its Conv's padding, side by side**: `x` made by a dispatch,
/// padded by one row above and two columns on the right, read by a Conv that pads one on every
/// side. The Pad goes, the Conv reads `x` with `[2, 1, 1, 3]`, the padded tensor has no place, and
/// the Conv's result takes no byte of `x` (before the fold `x` was free once the Pad had read it).
///
/// **Mutations.** The amounts read `[left, top, right, bottom]`: `[1, 2, 3, 1]`. The Conv's own
/// padding left out: `[1, 0, 0, 2]`. The stated list keeps the Conv's read of the padded tensor: no
/// plan, so no fold.
#[test]
fn a_zero_pad_of_a_plane_is_its_convs_padding() {
    let (program, loose) = program_of(
        &[PLANE, PLANE, &[1, 4, 9, 10], PLANE, PLANE],
        vec![
            other(&[0], 1),
            pad(1, 2, &[0, 0, 1, 0, 0, 0, 0, 2], false),
            conv(2, 3, [1; 4]),
            other(&[3], 4),
        ],
    );
    let steps = list_of(&program);
    let before = tight(&program, &loose, &steps);
    // the plan before gave the Conv's result the bytes of `x`
    assert_eq!(before.locations[1], before.locations[3]);
    let folding = fold_pads(&program, &before, &BTreeMap::new(), &steps, |_| true).unwrap();
    assert_eq!(
        folding.folds,
        vec![PadFold {
            pad: 1,
            conv: 2,
            source: 1,
            pads: [2, 1, 1, 3],
            edge: false,
        }]
    );
    assert_eq!(folding.arena.locations[2], ValueLocation::Absorbed);
    let (ValueLocation::Arena(x), ValueLocation::Arena(result)) =
        (folding.arena.locations[1], folding.arena.locations[3])
    else {
        panic!("both live in the arena");
    };
    assert!(x.abs_diff(result) >= 4 * 4 * 8 * 8, "{x} {result}");
    assert!(folding.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
}

/// **A Pad of one row is its Conv's padding through the view the Conv reads it by**: `[N, C, W]`
/// padded on its last axis, read as `[N, C, 1, W']`. By `+0.0` the amounts are added to the Conv's
/// left and right; by its border they are the Conv's whole padding, and a Conv with padding of its
/// own keeps the Pad (zeros outside a repeated border are not a border).
///
/// **Mutations.** The row's amounts read as the plane's rows: `[3, 0, 5, 0]`. A border folded
/// whatever the Conv pads: the third case folds.
#[test]
fn a_pad_of_one_row_folds_through_its_view() {
    let row: &[u64] = &[1, 4, 16];
    let case = |edge: bool, own: [u64; 4]| {
        let (program, loose) = program_of(
            &[
                row,
                &[1, 4, 24],
                &[1, 4, 1, 24],
                &[1, 4, 1, 22],
                &[1, 4, 1, 22],
            ],
            vec![
                pad(0, 1, &[0, 0, 3, 0, 0, 5], edge),
                conv(2, 3, own),
                other(&[3], 4),
            ],
        );
        // value 2 is value 1's bytes: the elided Unsqueeze
        let views = BTreeMap::from([(2, 1)]);
        folds(&program, &loose, &views).folds
    };
    assert_eq!(
        case(false, [0, 1, 0, 1]),
        vec![PadFold {
            pad: 0,
            conv: 1,
            source: 0,
            pads: [0, 4, 0, 6],
            edge: false,
        }]
    );
    assert_eq!(
        case(true, [0; 4]),
        vec![PadFold {
            pad: 0,
            conv: 1,
            source: 0,
            pads: [0, 3, 0, 5],
            edge: true,
        }]
    );
    assert_eq!(case(true, [0, 1, 0, 1]), Vec::new());
}

/// **A Pad of a plane by its border is the padding of a Conv with none of its own**: `[1, 4, 8, 8]`
/// padded by its border one row above, two columns left, three rows below and four columns right
/// before a 3x3 Conv folds with those amounts and the border; the same Pad before a Conv that pads by
/// its own stays (zeros outside a repeated border are not a border).
///
/// **Mutations.** The border dropped from the fold: the first case differs. A border folded whatever
/// the Conv pads: the second case folds.
#[test]
fn a_border_pad_of_a_plane_is_the_padding_of_a_conv_with_none() {
    let case = |own: [u64; 4]| {
        let out = 12 - 2 + 2 * own[0];
        let (program, loose) = program_of(
            &[
                PLANE,
                &[1, 4, 12, 14],
                &[1, 4, out, out + 2],
                &[1, 4, out, out + 2],
            ],
            vec![
                pad(0, 1, &[0, 0, 1, 2, 0, 0, 3, 4], true),
                conv(1, 2, own),
                other(&[2], 3),
            ],
        );
        folds(&program, &loose, &BTreeMap::new()).folds
    };
    assert_eq!(
        case([0; 4]),
        vec![PadFold {
            pad: 0,
            conv: 1,
            source: 0,
            pads: [1, 2, 3, 4],
            edge: true,
        }]
    );
    assert_eq!(case([1; 4]), Vec::new());
}

/// **What is no Conv's padding stays a Pad**: a constant that is not `+0.0` (`-0.0` among them: a
/// Conv's padding is `+0.0`), amounts on the batch or the channels, a result two dispatches read, a
/// result that is an output port, a reader that is no Conv, a Conv that reads it as another operand,
/// a dispatch between the two that writes the Pad's input, and a backend that does not take it.
///
/// **Mutations.** Each of these conditions dropped folds its case: the constant's test, the leading
/// amounts', the port's, the writer in between, the backend's answer. (A second reader and a Conv
/// that reads the padded tensor as another operand are refused by the plan as well: the list
/// without the Pad would read a tensor nothing wrote.)
#[test]
fn what_is_no_convs_padding_stays_a_pad() {
    let padded: &[u64] = &[1, 4, 10, 10];
    let pads: &[u64] = &[0, 0, 1, 1, 0, 0, 1, 1];
    let none = |program: &GraphProgram, loose: &ArenaPlan| {
        assert_eq!(folds(program, loose, &BTreeMap::new()).folds, Vec::new());
    };
    // the folding case the others differ from by one thing
    let base = || vec![other(&[0], 1), pad(1, 2, pads, false), conv(2, 3, [0; 4])];
    let dims: &[&[u64]] = &[PLANE, PLANE, padded, PLANE, PLANE];
    let with = |nodes: Vec<GraphNode>| program_of(dims, nodes);
    {
        let mut nodes = base();
        nodes.push(other(&[3], 4));
        let (program, loose) = with(nodes);
        assert_eq!(folds(&program, &loose, &BTreeMap::new()).folds.len(), 1);
        // the backend's answer
        let steps = list_of(&program);
        let before = tight(&program, &loose, &steps);
        let refused = fold_pads(&program, &before, &BTreeMap::new(), &steps, |_| false).unwrap();
        assert_eq!(refused.folds, Vec::new());
        assert_eq!(refused.arena, before);
    }
    for value in [1.0_f32.to_bits(), (-0.0_f32).to_bits()] {
        let mut nodes = base();
        if let GraphOp::Pad {
            value: constant, ..
        } = &mut nodes[1].op
        {
            *constant = value;
        }
        nodes.push(other(&[3], 4));
        let (program, loose) = with(nodes);
        none(&program, &loose);
    }
    {
        // a channel added in front
        let (program, loose) = program_of(
            &[PLANE, PLANE, &[1, 5, 8, 8], &[1, 5, 6, 6], &[1, 5, 6, 6]],
            vec![
                other(&[0], 1),
                pad(1, 2, &[0, 1, 0, 0, 0, 0, 0, 0], false),
                conv(2, 3, [0; 4]),
                other(&[3], 4),
            ],
        );
        none(&program, &loose);
    }
    {
        // a second reader of the padded tensor
        let mut nodes = base();
        nodes.push(other(&[3, 2], 4));
        let (program, loose) = with(nodes);
        none(&program, &loose);
    }
    {
        // the padded tensor is an output port too, filled by the plan's copy after the last node
        let mut nodes = base();
        nodes.push(other(&[3], 4));
        let (mut program, loose) = with(nodes);
        program.outputs.push(2);
        none(&program, &loose);
    }
    {
        // its reader is no Conv
        let mut nodes = base();
        nodes[2] = other(&[2], 3);
        nodes.push(other(&[3], 4));
        let (program, loose) = with(nodes);
        none(&program, &loose);
    }
    {
        // the Conv reads it as its second operand
        let mut nodes = base();
        nodes[2].operands = vec![1, 2];
        nodes.push(other(&[3], 4));
        let (program, loose) = with(nodes);
        none(&program, &loose);
    }
    {
        // a dispatch between the two writes the Pad's input again
        let (program, loose) = with(vec![
            other(&[0], 1),
            pad(1, 2, pads, false),
            other(&[0], 1),
            conv(2, 3, [0; 4]),
            other(&[3, 1], 4),
        ]);
        let steps = list_of(&program);
        let folding = fold_pads(&program, &loose, &BTreeMap::new(), &steps, |_| true).unwrap();
        assert_eq!(folding.folds, Vec::new());
    }
}

/// **Each Pad folds into its own Conv, and a Conv need not be the next dispatch**: two branches of
/// one input, their Pads first and their Convs after, one of them a Pad the backend does not take.
///
/// **Mutation.** Only a Conv that is the very next dispatch takes its Pad: nothing folds.
#[test]
fn a_conv_takes_its_pad_across_other_dispatches() {
    let padded: &[u64] = &[1, 4, 10, 10];
    let pads: &[u64] = &[0, 0, 1, 1, 0, 0, 1, 1];
    let (program, loose) = program_of(
        &[PLANE, PLANE, PLANE, padded, padded, PLANE, PLANE, PLANE],
        vec![
            other(&[0], 1),
            other(&[0], 2),
            pad(1, 3, pads, false),
            pad(2, 4, pads, false),
            conv(3, 5, [0; 4]),
            conv(4, 6, [0; 4]),
            other(&[5, 6], 7),
        ],
    );
    let steps = list_of(&program);
    let before = tight(&program, &loose, &steps);
    let all = fold_pads(&program, &before, &BTreeMap::new(), &steps, |_| true).unwrap();
    assert_eq!(
        all.folds
            .iter()
            .map(|fold| (fold.pad, fold.conv, fold.source))
            .collect::<Vec<_>>(),
        vec![(2, 4, 1), (3, 5, 2)]
    );
    assert!(all.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
    let one = fold_pads(&program, &before, &BTreeMap::new(), &steps, |fold| {
        fold.source == 2
    })
    .unwrap();
    assert_eq!(one.folds.len(), 1);
    assert_eq!(one.folds[0].pad, 3);
    assert_eq!(one.arena.locations[4], ValueLocation::Absorbed);
    assert!(matches!(one.arena.locations[3], ValueLocation::Arena(_)));
}
