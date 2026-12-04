// =============================================================================
// File: folded_norms.rs
// Description: `fold_channel_norms`, device-free: which `Transpose -> LayerNormalization ->
//              Transpose` sites of a backend's list are one layer norm over the channels, by the
//              planner's one rule, and that the list without the Transposes is planned so the
//              folded dispatch never writes the source it reads.
// Example: cargo test -p tenta-schedule --test folded_norms
// =============================================================================

use std::collections::BTreeMap;
use tenta_schedule::graph::{
    ArenaPlan, ChannelNorm, ChannelNormFolding, Dim, GraphNode, GraphOp, GraphProgram, NodeStep,
    PadFold, PlacedCopy, PlacedStep, ValueLocation, fold_channel_norms, fold_pads,
    plan_stated_steps,
};

/// Where a value of a test program lives before any plan.
#[derive(Clone, Copy)]
enum Kind {
    Input,
    Weight,
    Arena,
    Output,
}

const IN: Kind = Kind::Input;
const WT: Kind = Kind::Weight;
const AR: Kind = Kind::Arena;
const OUT: Kind = Kind::Output;

/// A program of `f32` values with these dimensions and places, and these nodes: each arena value
/// at its own bytes (the loose plan a backend narrows).
fn program_of(values: &[(&[Dim], Kind)], nodes: Vec<GraphNode>) -> (GraphProgram, ArenaPlan) {
    let count = |kind: fn(&Kind) -> bool| values.iter().filter(|(_, at)| kind(at)).count();
    let mut outputs = Vec::new();
    let mut input_symbols = Vec::new();
    let (mut inputs, mut weights, mut at) = (0, 0, 0_u64);
    let mut locations = Vec::new();
    for (value, (dims, kind)) in values.iter().enumerate() {
        locations.push(match kind {
            Kind::Input => {
                inputs += 1;
                input_symbols.push(vec![0; dims.len()]);
                ValueLocation::Input(inputs - 1)
            }
            Kind::Weight => {
                weights += 1;
                ValueLocation::Weight(weights - 1)
            }
            Kind::Arena => {
                let place = ValueLocation::Arena(at);
                let elements: u64 = dims
                    .iter()
                    .map(|dim| match dim {
                        Dim::Static(extent) => *extent,
                        _ => 16,
                    })
                    .product();
                at += (elements * 4).next_multiple_of(64);
                place
            }
            Kind::Output => {
                outputs.push(value as u32);
                ValueLocation::Output(outputs.len() - 1)
            }
        });
    }
    let program = GraphProgram {
        input_count: count(|kind| matches!(kind, Kind::Input)) as u32,
        weight_count: count(|kind| matches!(kind, Kind::Weight)) as u32,
        // 66 is the `f32` tensor dtype code
        dtypes: vec![66; values.len()],
        dims: values.iter().map(|(dims, _)| dims.to_vec()).collect(),
        expressions: Vec::new(),
        nodes,
        outputs,
        input_symbols,
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let before = ArenaPlan {
        arena_bytes_per_seat: at,
        steps: 0,
        locations,
        copies: Vec::new(),
    };
    (program, before)
}

fn node(op: GraphOp, operands: &[u32], result: u32) -> GraphNode {
    GraphNode {
        op,
        dtype: 66,
        operands: operands.to_vec(),
        result,
    }
}

fn transpose(perm: &[usize], x: u32, result: u32) -> GraphNode {
    node(
        GraphOp::Transpose {
            perm: perm.to_vec(),
        },
        &[x],
        result,
    )
}

const EPSILON: u32 = 0x3727_c5ac;

fn norm(operands: &[u32], result: u32) -> GraphNode {
    node(GraphOp::LayerNorm { epsilon: EPSILON }, operands, result)
}

/// Any other operation of `operands` into `result`.
fn other(operands: &[u32], result: u32) -> GraphNode {
    node(GraphOp::Identity, operands, result)
}

fn s(extents: &[u64]) -> Vec<Dim> {
    extents.iter().map(|extent| Dim::Static(*extent)).collect()
}

/// The list a backend runs for the program one dispatch a node, each reading its node's operands
/// and writing its result, with `widths[value]` stated where the map names one.
fn list_of(program: &GraphProgram, widths: &BTreeMap<u32, u8>) -> Vec<NodeStep> {
    program
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| NodeStep {
            step: PlacedStep {
                reads: node.operands.clone(),
                write: Some(node.result),
                copy: PlacedCopy::None,
                stored_width: widths.get(&node.result).copied(),
            },
            node: Some(index),
            part: None,
        })
        .collect()
}

/// The tight plan of a list one dispatch a step, which a backend holds before it folds.
fn tight(
    program: &GraphProgram,
    loose: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[NodeStep],
) -> ArenaPlan {
    let stated: Vec<PlacedStep> = steps.iter().map(|step| step.step.clone()).collect();
    plan_stated_steps(program, loose, views, &stated)
        .unwrap()
        .unwrap()
}

fn folds_of(
    program: &GraphProgram,
    loose: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    widths: &BTreeMap<u32, u8>,
) -> Vec<ChannelNorm> {
    let steps = list_of(program, widths);
    let before = tight(program, loose, views, &steps);
    fold_channel_norms(program, &before, views, &steps, |_| true)
        .unwrap()
        .folds
}

/// The values of the site the other tests change one thing of: the input port `[2, 8, 6]` (0),
/// the scale (1) and the bias (2) of `[8]`, the source made by a dispatch (3), the first
/// Transpose's result `[2, 6, 8]` (4), the norm's (5), the second Transpose's `[2, 8, 6]` (6), and
/// the output port (7).
fn site_values() -> Vec<(Vec<Dim>, Kind)> {
    vec![
        (s(&[2, 8, 6]), IN),
        (s(&[8]), WT),
        (s(&[8]), WT),
        (s(&[2, 8, 6]), AR),
        (s(&[2, 6, 8]), AR),
        (s(&[2, 6, 8]), AR),
        (s(&[2, 8, 6]), AR),
        (s(&[2, 8, 6]), OUT),
    ]
}

fn site_nodes() -> Vec<GraphNode> {
    vec![
        other(&[0], 3),
        transpose(&[0, 2, 1], 3, 4),
        norm(&[4, 1, 2], 5),
        transpose(&[0, 2, 1], 5, 6),
        other(&[6], 7),
    ]
}

fn with(values: &[(Vec<Dim>, Kind)], nodes: Vec<GraphNode>) -> (GraphProgram, ArenaPlan) {
    let values: Vec<(&[Dim], Kind)> = values
        .iter()
        .map(|(dims, kind)| (dims.as_slice(), *kind))
        .collect();
    program_of(&values, nodes)
}

const SITE: ChannelNorm = ChannelNorm {
    first: 1,
    norm: 2,
    second: 3,
    source: 3,
    scale: 1,
    bias: Some(2),
    epsilon: EPSILON,
};

/// **A layer norm between two Transposes of the last two axes is one norm over the channels**:
/// the source `[2, 8, 6]` made by a dispatch, transposed to `[2, 6, 8]`, normalized over its last
/// axis with a scale and a bias of `[8]`, and transposed back. Both Transposes and the norm's
/// dispatch fold into the second Transpose's place, which reads the source, the scale and the
/// bias; the two middle results have no place, and the folded result takes no byte of the source.
/// A norm without a bias folds with none.
///
/// **Mutations.** The folded dispatch at the first Transpose's place, the bias dropped from the
/// fold, or the stated list still reading the norm's result: an assertion fails (the last plans
/// nothing, so nothing folds).
#[test]
fn a_norm_between_two_swaps_is_a_norm_over_the_channels() {
    let (program, loose) = with(&site_values(), site_nodes());
    let steps = list_of(&program, &BTreeMap::new());
    let before = tight(&program, &loose, &BTreeMap::new(), &steps);
    let ChannelNormFolding { folds, arena } =
        fold_channel_norms(&program, &before, &BTreeMap::new(), &steps, |_| true).unwrap();
    assert_eq!(folds, vec![SITE]);
    assert_eq!(arena.locations[4], ValueLocation::Absorbed);
    assert_eq!(arena.locations[5], ValueLocation::Absorbed);
    let (ValueLocation::Arena(source), ValueLocation::Arena(result)) =
        (arena.locations[3], arena.locations[6])
    else {
        panic!("the source and the result live in the arena");
    };
    assert!(
        source.abs_diff(result) >= 2 * 8 * 6 * 4,
        "{source} {result}"
    );
    assert!(arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
    // a norm with no bias
    let mut nodes = site_nodes();
    nodes[2] = norm(&[4, 1], 5);
    let (program, loose) = with(&site_values(), nodes);
    assert_eq!(
        folds_of(&program, &loose, &BTreeMap::new(), &BTreeMap::new()),
        vec![ChannelNorm { bias: None, ..SITE }]
    );
}

/// **A middle value someone else reads stays**: the first Transpose's or the norm's result read by
/// another dispatch, named by an output port, or read by another dispatch through a view of it;
/// the site keeps its three dispatches.
///
/// **Mutation.** Readers counted without the views, or the port's check dropped: a case folds.
#[test]
fn a_middle_value_with_another_reader_stays() {
    let none = |program: &GraphProgram, loose: &ArenaPlan, views: &BTreeMap<u32, u32>| {
        assert_eq!(
            folds_of(program, loose, views, &BTreeMap::new()),
            Vec::new()
        );
    };
    for middle in [4, 5] {
        // another reader
        let mut values = site_values();
        values.push((s(&[2, 8, 6]), OUT));
        let mut nodes = site_nodes();
        nodes.push(other(&[middle], 8));
        let (program, loose) = with(&values, nodes);
        none(&program, &loose, &BTreeMap::new());
        // an output port
        let (mut program, loose) = with(&site_values(), site_nodes());
        program.outputs.push(middle);
        none(&program, &loose, &BTreeMap::new());
        // a view of it read by another dispatch
        let mut values = site_values();
        values.push((s(&[96]), AR));
        values.push((s(&[96]), OUT));
        let mut nodes = site_nodes();
        nodes.push(other(&[8], 9));
        let (program, loose) = with(&values, nodes);
        none(&program, &loose, &BTreeMap::from([(8, middle)]));
    }
}

/// **A source written between the two Transposes stays**: a dispatch after the first Transpose
/// and before the second writes the source again, which the folded dispatch would read at the
/// second's place.
///
/// **Mutation.** The writer in between not looked for: the site folds.
#[test]
fn a_source_written_between_stays() {
    let mut nodes = site_nodes();
    nodes.insert(2, other(&[0], 3));
    let mut values = site_values();
    values.push((s(&[2, 8, 6]), OUT));
    nodes.push(other(&[3], 8));
    let (program, loose) = with(&values, nodes);
    let steps = list_of(&program, &BTreeMap::new());
    let folding = fold_channel_norms(&program, &loose, &BTreeMap::new(), &steps, |_| true).unwrap();
    assert_eq!(folding.folds, Vec::new());
    assert_eq!(folding.arena, loose);
}

/// **Other permutations, ranks, channels and stored widths stay**: a Transpose by `[0, 1, 2]` or
/// `[1, 0, 2]`, a second Transpose by another permutation than the first, a source of rank 4,
/// channels that are an expression, a scale that is no weight or of another extent, a norm that
/// reads the source itself, and under stored widths a first Transpose that converts the source or
/// a second that converts the norm's result. One width for all four values folds.
///
/// **Mutations.** Each check dropped folds its case: the permutation's, the rank's, the static
/// channels', the weight's, the widths'.
#[test]
fn other_permutations_ranks_and_widths_stay() {
    let none = |program: &GraphProgram, loose: &ArenaPlan, widths: &BTreeMap<u32, u8>| {
        assert_eq!(
            folds_of(program, loose, &BTreeMap::new(), widths),
            Vec::new()
        );
    };
    let no_widths = BTreeMap::new();
    // a first Transpose by another permutation (its result keeps `[2, 8, 6]` or moves the batch)
    for (perm, dims) in [([0, 1, 2], [2, 8, 6]), ([1, 0, 2], [8, 2, 6])] {
        let mut values = site_values();
        values[4].0 = s(&dims);
        values[5].0 = s(&dims);
        let mut nodes = site_nodes();
        nodes[1] = transpose(&perm, 3, 4);
        let (program, loose) = with(&values, nodes);
        none(&program, &loose, &no_widths);
    }
    {
        // the second Transpose by another permutation
        let mut values = site_values();
        values[6].0 = s(&[6, 2, 8]);
        values[7].0 = s(&[6, 2, 8]);
        let mut nodes = site_nodes();
        nodes[3] = transpose(&[1, 0, 2], 5, 6);
        let (program, loose) = with(&values, nodes);
        none(&program, &loose, &no_widths);
    }
    {
        // a source of rank 4, the last two axes swapped
        let mut values = site_values();
        for (value, dims) in [
            (0, [2, 1, 8, 6]),
            (3, [2, 1, 8, 6]),
            (4, [2, 1, 6, 8]),
            (5, [2, 1, 6, 8]),
            (6, [2, 1, 8, 6]),
            (7, [2, 1, 8, 6]),
        ] {
            values[value].0 = s(&dims);
        }
        let mut nodes = site_nodes();
        nodes[1] = transpose(&[0, 1, 3, 2], 3, 4);
        nodes[3] = transpose(&[0, 1, 3, 2], 5, 6);
        let (program, loose) = with(&values, nodes);
        none(&program, &loose, &no_widths);
    }
    {
        // channels that are an expression
        let mut values = site_values();
        for value in [0, 3, 6, 7] {
            values[value].0[1] = Dim::Expr(0);
        }
        for value in [1, 2, 4, 5] {
            let last = values[value].0.len() - 1;
            values[value].0[last] = Dim::Expr(0);
        }
        // (no plan sizes an expression the test does not define: the site is refused before any)
        let (program, loose) = with(&values, site_nodes());
        let steps = list_of(&program, &no_widths);
        let folding =
            fold_channel_norms(&program, &loose, &BTreeMap::new(), &steps, |_| true).unwrap();
        assert_eq!(folding.folds, Vec::new());
    }
    {
        // a scale that is no weight, and one of another extent
        let mut values = site_values();
        values[1].1 = AR;
        let mut nodes = site_nodes();
        nodes.insert(0, other(&[0], 1));
        let (program, loose) = with(&values, nodes);
        none(&program, &loose, &no_widths);
        let mut values = site_values();
        values[2].0 = s(&[6]);
        let (program, loose) = with(&values, site_nodes());
        none(&program, &loose, &no_widths);
    }
    {
        // the norm reads the source itself, not the first Transpose's result
        let mut values = site_values();
        values.push((s(&[2, 6, 8]), OUT));
        let mut nodes = site_nodes();
        nodes[2] = norm(&[3, 1, 2], 5);
        nodes.push(other(&[4], 8));
        let (program, loose) = with(&values, nodes);
        none(&program, &loose, &no_widths);
    }
    // stored widths: the source at four bytes and the first result at two, the norm's result at
    // two and the second's at four; all four at two fold
    let (program, loose) = with(&site_values(), site_nodes());
    none(&program, &loose, &BTreeMap::from([(4, 2), (5, 2), (6, 2)]));
    none(&program, &loose, &BTreeMap::from([(3, 2), (4, 2), (5, 2)]));
    assert_eq!(
        folds_of(
            &program,
            &loose,
            &BTreeMap::new(),
            &BTreeMap::from([(3, 2), (4, 2), (5, 2), (6, 2)])
        ),
        vec![SITE]
    );
}

/// **A norm the backend declines keeps the plan**: with `takes` false nothing folds and the plan
/// is the one handed in; with `takes` naming one of two sites, that one alone folds.
///
/// **Mutation.** Folds kept whatever the backend answers: the first case folds.
#[test]
fn a_declined_norm_keeps_the_plan() {
    let (program, loose) = with(&site_values(), site_nodes());
    let steps = list_of(&program, &BTreeMap::new());
    let before = tight(&program, &loose, &BTreeMap::new(), &steps);
    let declined =
        fold_channel_norms(&program, &before, &BTreeMap::new(), &steps, |_| false).unwrap();
    assert_eq!(declined.folds, Vec::new());
    assert_eq!(declined.arena, before);
    // two sites, one after the other, the second over the first's result
    let mut values = site_values();
    values.pop();
    values.extend([
        (s(&[2, 6, 8]), AR),
        (s(&[2, 6, 8]), AR),
        (s(&[2, 8, 6]), AR),
        (s(&[2, 8, 6]), OUT),
    ]);
    let mut nodes = site_nodes();
    nodes.pop();
    nodes.extend([
        transpose(&[0, 2, 1], 6, 7),
        norm(&[7, 1, 2], 8),
        transpose(&[0, 2, 1], 8, 9),
        other(&[9], 10),
    ]);
    let (program, loose) = with(&values, nodes);
    let steps = list_of(&program, &BTreeMap::new());
    let before = tight(&program, &loose, &BTreeMap::new(), &steps);
    let all = fold_channel_norms(&program, &before, &BTreeMap::new(), &steps, |_| true).unwrap();
    assert_eq!(
        all.folds
            .iter()
            .map(|fold| (fold.first, fold.second, fold.source))
            .collect::<Vec<_>>(),
        vec![(1, 3, 3), (4, 6, 6)]
    );
    let one = fold_channel_norms(&program, &before, &BTreeMap::new(), &steps, |fold| {
        fold.source == 6
    })
    .unwrap();
    assert_eq!(one.folds.len(), 1);
    assert_eq!(one.folds[0].first, 4);
    assert!(matches!(one.arena.locations[4], ValueLocation::Arena(_)));
    assert_eq!(one.arena.locations[7], ValueLocation::Absorbed);
}

/// **A folded norm and then a folded Pad**: the second Transpose's result `[1, 4, 16]` padded on
/// its row and read through an Unsqueeze by a Conv. The planner's rules run in order, each over
/// the list and the plan the one before left: the norm folds, then the Pad folds into its Conv
/// with the second Transpose's result as its source.
///
/// **Mutation.** The Pad rule run over the list before the norm's fold: its plan still holds the
/// Transposes, so the list the backend runs and the plan disagree (the test builds the list from
/// the fold).
#[test]
fn a_folded_norm_then_a_folded_pad() {
    let values: Vec<(Vec<Dim>, Kind)> = vec![
        (s(&[1, 4, 16]), IN),
        (s(&[4]), WT),
        (s(&[4]), WT),
        (s(&[1, 4, 16]), AR),
        (s(&[1, 16, 4]), AR),
        (s(&[1, 16, 4]), AR),
        (s(&[1, 4, 16]), AR),
        (s(&[1, 4, 24]), AR),
        (s(&[1, 4, 1, 24]), AR),
        (s(&[1, 4, 1, 22]), AR),
        (s(&[1, 4, 1, 22]), OUT),
    ];
    let nodes = vec![
        other(&[0], 3),
        transpose(&[0, 2, 1], 3, 4),
        norm(&[4, 1, 2], 5),
        transpose(&[0, 2, 1], 5, 6),
        node(
            GraphOp::Pad {
                pads: vec![0, 0, 3, 0, 0, 5],
                edge: false,
                value: 0,
            },
            &[6],
            7,
        ),
        node(
            GraphOp::Conv {
                group: 1,
                kernel: [1, 3],
                pads: [0; 4],
                strides: [1, 1],
                dilations: [1, 1],
            },
            &[8],
            9,
        ),
        other(&[9], 10),
    ];
    let (program, loose) = with(&values, nodes);
    // value 8 is value 7's bytes: the elided Unsqueeze
    let views = BTreeMap::from([(8, 7)]);
    let steps = list_of(&program, &BTreeMap::new());
    let before = tight(&program, &loose, &views, &steps);
    let norms = fold_channel_norms(&program, &before, &views, &steps, |_| true).unwrap();
    assert_eq!(norms.folds.len(), 1);
    let fold = norms.folds[0];
    let folded: Vec<NodeStep> = steps
        .iter()
        .enumerate()
        .filter(|(at, _)| *at != fold.first && *at != fold.norm)
        .map(|(at, step)| {
            let mut step = step.clone();
            if at == fold.second {
                step.step.reads = vec![fold.source, fold.scale, fold.bias.unwrap()];
            }
            step
        })
        .collect();
    let pads = fold_pads(&program, &norms.arena, &views, &folded, |_| true).unwrap();
    assert_eq!(
        pads.folds,
        vec![PadFold {
            pad: 2,
            conv: 3,
            source: 6,
            pads: [0, 3, 0, 5],
            edge: false,
        }]
    );
    assert_eq!(pads.arena.locations[7], ValueLocation::Absorbed);
    assert!(pads.arena.arena_bytes_per_seat <= norms.arena.arena_bytes_per_seat);
}
