// =============================================================================
// File: composed_copies.rs
// Description: `copy_tables`, `compose_copy_tables` and `compose_copies`, device-free: each pair of
//              copy kinds composed and checked element by element against the two copies applied
//              to an index tensor, every refusal of the rule, and the chains of Supertonic-3's
//              vector estimator.
// Example: cargo test -p tenta-schedule --test composed_copies
// =============================================================================

use std::collections::BTreeMap;
use tenta_execution_artifact::{OnnxGraphParseLimits, decode_onnx_graph_head};
use tenta_schedule::byte_input::fold_byte_ports;
use tenta_schedule::graph::{
    ArenaPlan, ComposedCopy, CopyComposition, CopyMap, Dim, FusedStep, GraphNode, GraphOp,
    GraphProgram, NVIDIA_GRAPH_BACKEND_ID, NodeStep, PlacedCopy, PlacedStep, ValueLocation, admit,
    backend_realizations, compose_copies, compose_copy_tables, copy_tables, fuse_views,
    plan_stated_steps,
};

// ---- a copy applied to an index tensor, by coordinates (no table) ----------------------------

/// The coordinates of element `index` of `dims`, row-major.
fn coordinates(dims: &[u64], mut index: u64) -> Vec<u64> {
    let mut at = vec![0; dims.len()];
    for axis in (0..dims.len()).rev() {
        at[axis] = index % dims[axis];
        index /= dims[axis];
    }
    at
}

/// The row-major index of `at` in `dims`.
fn index_of(dims: &[u64], at: &[u64]) -> u64 {
    dims.iter()
        .zip(at)
        .fold(0, |index, (extent, c)| index * extent + c)
}

/// The elements a Slice-13 selection takes of an axis of `extent`, by the specification's walk.
fn walk(extent: u64, start: i64, end: i64, step: i64) -> Vec<u64> {
    let extent = extent as i64;
    let wrap = |v: i64| if v < 0 { v + extent } else { v };
    let (mut at, end) = if step > 0 {
        (wrap(start).clamp(0, extent), wrap(end).clamp(0, extent))
    } else {
        (
            wrap(start).clamp(0, extent - 1),
            wrap(end).clamp(-1, extent - 1),
        )
    };
    let mut taken = Vec::new();
    while (step > 0 && at < end) || (step < 0 && at > end) {
        taken.push(at as u64);
        at += step;
    }
    taken
}

/// The coordinates of the source element a copy reads for the coordinates of an element it writes.
type Read = Box<dyn Fn(&[u64]) -> Vec<u64>>;

/// A copy as a function of the coordinates of what it writes, and the dimensions of what it writes.
struct Copy {
    writes: Vec<u64>,
    read: Read,
}

/// A copy as a test states it: its operation, its operands' dimensions, its part (a Concat's) and,
/// for a second copy, the view of the middle it reads; for a refusal, the result's dimensions.
type Stated = (GraphOp, Vec<Vec<u64>>, Option<usize>, Vec<u64>);

/// `op` over its operands of `operands` (a Concat part: operand `part`), by the operation's
/// definition.
fn copy_of(op: &GraphOp, operands: &[Vec<u64>], part: Option<usize>) -> Copy {
    let source = operands[part.unwrap_or(0)].clone();
    match op.clone() {
        GraphOp::Slice {
            starts,
            ends,
            axes,
            steps,
        } => {
            let rank = source.len() as i64;
            let mut taken: Vec<Vec<u64>> = source.iter().map(|e| (0..*e).collect()).collect();
            for (((axis, start), end), step) in axes.iter().zip(&starts).zip(&ends).zip(&steps) {
                let axis = (if *axis < 0 { axis + rank } else { *axis }) as usize;
                let kept = walk(taken[axis].len() as u64, *start, *end, *step);
                taken[axis] = kept.iter().map(|at| taken[axis][*at as usize]).collect();
            }
            Copy {
                writes: taken.iter().map(|t| t.len() as u64).collect(),
                read: Box::new(move |at| {
                    at.iter()
                        .enumerate()
                        .map(|(axis, c)| taken[axis][*c as usize])
                        .collect()
                }),
            }
        }
        GraphOp::Transpose { perm } => Copy {
            writes: perm.iter().map(|axis| source[*axis]).collect(),
            read: Box::new(move |at| {
                let mut read = vec![0; perm.len()];
                for (axis, from) in perm.iter().enumerate() {
                    read[*from] = at[axis];
                }
                read
            }),
        },
        GraphOp::Expand { shape } => {
            let lead = shape.len() - source.len();
            let own = source.clone();
            Copy {
                writes: shape,
                read: Box::new(move |at| {
                    own.iter()
                        .enumerate()
                        .map(|(axis, extent)| if *extent == 1 { 0 } else { at[axis + lead] })
                        .collect()
                }),
            }
        }
        GraphOp::Tile { repeats } => {
            let own = source.clone();
            Copy {
                writes: source.iter().zip(&repeats).map(|(e, r)| e * r).collect(),
                read: Box::new(move |at| at.iter().zip(&own).map(|(c, e)| c % e).collect()),
            }
        }
        // a part copies its operand whole into its box
        GraphOp::Concat { .. } => Copy {
            writes: source,
            read: Box::new(|at| at.to_vec()),
        },
        other => panic!("{other:?} is no copy"),
    }
}

/// The source index each element of `second` reads when `first` writes the middle from an index
/// tensor of `first_source` and `second` reads the middle through a view of dimensions `view`.
fn applied(first: &Copy, first_source: &[u64], second: &Copy, view: &[u64]) -> Vec<u64> {
    let count: u64 = second.writes.iter().product();
    (0..count)
        .map(|element| {
            let at = coordinates(&second.writes, element);
            let middle = index_of(view, &(second.read)(&at));
            let in_middle = coordinates(&first.writes, middle);
            index_of(first_source, &(first.read)(&in_middle))
        })
        .collect()
}

/// Every source offset a map names, row-major over its box.
fn offsets(map: &CopyMap) -> Vec<u64> {
    let extents = map.extents();
    let count: u64 = extents.iter().product();
    (0..count)
        .map(|element| map.offset(&coordinates(&extents, element)).unwrap())
        .collect()
}

/// A map over a whole result.
fn whole(tables: &[Vec<u64>]) -> CopyMap {
    CopyMap {
        tables: tables.to_vec(),
        origin: vec![0; tables.len()],
    }
}

fn slice(axis: i64, start: i64, end: i64, step: i64) -> GraphOp {
    GraphOp::Slice {
        starts: vec![start],
        ends: vec![end],
        axes: vec![axis],
        steps: vec![step],
    }
}

fn transpose_op(perm: &[usize]) -> GraphOp {
    GraphOp::Transpose {
        perm: perm.to_vec(),
    }
}

/// **Each pair of copy kinds composes to the elements of the two copies**: a first copy (a Slice
/// with a step, a Slice that walks backwards, two selections of one axis in a row, a Transpose, an
/// Expand, a Tile) writes a middle from an index tensor; a second copy (a Slice forwards and
/// backwards, two Transposes, an Expand, a Tile, either part of a Concat, and a Slice through a
/// view that inserts a unit axis) reads it; the composed map names, for every element, the source
/// index the two copies moved there. `copy_tables` of each first copy alone names its own reads.
///
/// **Mutations.** A Slice's start counted at the result's stride, a negative step's clamp of the
/// forward walk, a Transpose's table taken from the result's axis, an Expand's lead axes kept, a
/// Tile's modulo by the result's extent, a composed offset without the unreached axes' first
/// entries, or a part's box without its origin: an element differs.
#[test]
fn each_pair_of_copies_composes_to_the_two_copies_elements() {
    let firsts: Vec<(Vec<u64>, GraphOp)> = vec![
        (vec![3, 4, 10], slice(2, 1, 9, 2)),
        (vec![3, 4, 10], slice(1, -1, -5, -1)),
        (
            vec![3, 4, 10],
            GraphOp::Slice {
                starts: vec![1, 2],
                ends: vec![10, 8],
                axes: vec![-1, 2],
                steps: vec![1, 3],
            },
        ),
        (vec![3, 4, 10], transpose_op(&[2, 0, 1])),
        (
            vec![1, 4, 1],
            GraphOp::Expand {
                shape: vec![3, 4, 5],
            },
        ),
        (
            vec![3, 2, 5],
            GraphOp::Tile {
                repeats: vec![1, 2, 2],
            },
        ),
    ];
    let mut checked = 0;
    for (source, first_op) in &firsts {
        let first = copy_of(first_op, std::slice::from_ref(source), None);
        let middle = first.writes.clone();
        let first_map =
            copy_tables(first_op, std::slice::from_ref(source), &middle, None).expect("a copy");
        let alone: Vec<u64> = (0..middle.iter().product())
            .map(|element| index_of(source, &(first.read)(&coordinates(&middle, element))))
            .collect();
        assert_eq!(offsets(&first_map), alone, "{first_op:?} alone");
        let [a, b, c] = middle[..] else {
            unreachable!()
        };
        // (the second copy, its operands, its part, the view of the middle it reads)
        let seconds: Vec<Stated> = vec![
            (
                slice(-1, 1, c as i64, 1),
                vec![middle.clone()],
                None,
                middle.clone(),
            ),
            (
                slice(0, -1, -10, -2),
                vec![middle.clone()],
                None,
                middle.clone(),
            ),
            (
                transpose_op(&[2, 1, 0]),
                vec![middle.clone()],
                None,
                middle.clone(),
            ),
            (
                transpose_op(&[1, 2, 0]),
                vec![middle.clone()],
                None,
                middle.clone(),
            ),
            (
                GraphOp::Expand {
                    shape: vec![2, a, b, c],
                },
                vec![middle.clone()],
                None,
                middle.clone(),
            ),
            (
                GraphOp::Tile {
                    repeats: vec![2, 1, 3],
                },
                vec![middle.clone()],
                None,
                middle.clone(),
            ),
            (
                GraphOp::Concat { axis: 1 },
                vec![middle.clone(), vec![a, 2, c]],
                Some(0),
                middle.clone(),
            ),
            (
                GraphOp::Concat { axis: -2 },
                vec![vec![a, 2, c], middle.clone()],
                Some(1),
                middle.clone(),
            ),
            (
                slice(3, 0, 1, 1),
                vec![vec![1, a, b, c]],
                None,
                vec![1, a, b, c],
            ),
        ];
        for (second_op, operands, part, view) in seconds {
            let second = copy_of(&second_op, &operands, part);
            let result: Vec<u64> = match (&second_op, part) {
                (GraphOp::Concat { axis }, Some(_)) => {
                    let axis = (if *axis < 0 { axis + 3 } else { *axis }) as usize;
                    let mut joined = operands[0].clone();
                    joined[axis] = operands.iter().map(|operand| operand[axis]).sum();
                    joined
                }
                _ => second.writes.clone(),
            };
            let second_map = copy_tables(&second_op, &operands, &result, part).expect("a copy");
            assert_eq!(second_map.extents(), second.writes, "{second_op:?}");
            let composed = compose_copy_tables(&second_map, &middle, &first_map)
                .unwrap_or_else(|| panic!("{first_op:?} then {second_op:?} composes"));
            assert_eq!(composed.origin, second_map.origin);
            assert_eq!(
                offsets(&composed),
                applied(&first, source, &second, &view),
                "{first_op:?} then {second_op:?}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 54);
}

/// **A composition that could carry is refused**: a second copy that reads the middle `[4, 6]`
/// through the view `[2, 12]` and transposes it reaches the middle's first axis from both of its
/// axes, so a composed offset is no sum of one table an axis; a first copy that writes a box (a
/// Concat part), or whose extents are not the middle's, composes nothing either. `copy_tables`
/// refuses a part of anything but a Concat, a Transpose that is no permutation, an Expand of an
/// extent that is neither the source's nor one, a Tile of extents that are no multiple, an empty
/// Slice, a result the copy does not give, an operation that computes, and parts that do not add up.
///
/// **Mutation.** The reaching axes not compared: the transposed view composes.
#[test]
fn a_composition_that_could_carry_is_refused() {
    let first = copy_tables(&transpose_op(&[1, 0]), &[vec![6, 4]], &[4, 6], None).unwrap();
    let second = copy_tables(&transpose_op(&[1, 0]), &[vec![2, 12]], &[12, 2], None).unwrap();
    assert_eq!(compose_copy_tables(&second, &[4, 6], &first), None);
    // a view that inserts a unit axis, read whole, composes
    let read = copy_tables(&slice(1, 0, 4, 1), &[vec![1, 4, 6]], &[1, 4, 6], None).unwrap();
    assert!(compose_copy_tables(&read, &[4, 6], &first).is_some());
    let part = copy_tables(
        &GraphOp::Concat { axis: 0 },
        &[vec![2, 6], vec![2, 6]],
        &[4, 6],
        Some(1),
    )
    .unwrap();
    assert_eq!(part.origin, [2, 0]);
    assert_eq!(compose_copy_tables(&read, &[4, 6], &part), None);
    assert_eq!(compose_copy_tables(&read, &[6, 4], &first), None);
    let refused: Vec<Stated> = vec![
        (transpose_op(&[1, 0]), vec![vec![2, 3]], Some(0), vec![3, 2]),
        (transpose_op(&[0, 0]), vec![vec![2, 3]], None, vec![2, 2]),
        (
            GraphOp::Expand { shape: vec![4, 3] },
            vec![vec![2, 3]],
            None,
            vec![4, 3],
        ),
        (
            GraphOp::Tile {
                repeats: vec![1, 2],
            },
            vec![vec![2, 3]],
            None,
            vec![2, 5],
        ),
        (slice(1, 2, 2, 1), vec![vec![2, 3]], None, vec![2, 0]),
        (slice(1, 0, 2, 1), vec![vec![2, 3]], None, vec![2, 3]),
        (GraphOp::Relu, vec![vec![2, 3]], None, vec![2, 3]),
        (
            GraphOp::Concat { axis: 1 },
            vec![vec![2, 3], vec![2, 3]],
            Some(0),
            vec![2, 5],
        ),
    ];
    for (op, operands, part, result) in refused {
        assert_eq!(copy_tables(&op, &operands, &result, part), None, "{op:?}");
    }
}

// ---- compose_copies over a list --------------------------------------------------------------

#[derive(Clone, Copy)]
enum Kind {
    Input,
    Arena,
    Output,
}

const IN: Kind = Kind::Input;
const AR: Kind = Kind::Arena;
const OUT: Kind = Kind::Output;

fn s(extents: &[u64]) -> Vec<Dim> {
    extents.iter().map(|extent| Dim::Static(*extent)).collect()
}

/// A program of `f32` values with these dimensions and places, each arena value at its own bytes
/// (the loose plan a backend narrows).
fn program_of(values: &[(Vec<Dim>, Kind)], nodes: Vec<GraphNode>) -> (GraphProgram, ArenaPlan) {
    let (mut inputs, mut outputs, mut input_symbols, mut at) = (0, Vec::new(), Vec::new(), 0_u64);
    let mut locations = Vec::new();
    for (value, (dims, kind)) in values.iter().enumerate() {
        locations.push(match kind {
            Kind::Input => {
                inputs += 1;
                input_symbols.push(vec![0; dims.len()]);
                ValueLocation::Input(inputs - 1)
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
        input_count: inputs as u32,
        weight_count: 0,
        dtypes: vec![66; values.len()],
        dims: values.iter().map(|(dims, _)| dims.clone()).collect(),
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

/// Any other operation of `operands` into `result`.
fn other(operands: &[u32], result: u32) -> GraphNode {
    node(GraphOp::Identity, operands, result)
}

/// The list a backend runs for the program: a Concat a dispatch an operand, each named as its part,
/// every other node one dispatch; `widths[value]` stated where the map names one.
fn list_of(program: &GraphProgram, widths: &BTreeMap<u32, u8>) -> Vec<NodeStep> {
    let mut steps = Vec::new();
    for (index, node) in program.nodes.iter().enumerate() {
        let stated = |reads: Vec<u32>, part: Option<usize>| NodeStep {
            step: PlacedStep {
                reads,
                write: Some(node.result),
                copy: PlacedCopy::None,
                stored_width: widths.get(&node.result).copied(),
            },
            node: Some(index),
            part,
        };
        if let GraphOp::Concat { .. } = node.op {
            for (part, operand) in node.operands.iter().enumerate() {
                steps.push(stated(vec![*operand], Some(part)));
            }
        } else {
            steps.push(stated(node.operands.clone(), None));
        }
    }
    steps
}

/// The plan of the list as stated, which a backend holds before the rule.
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

/// The rule over `steps`, every copy taken, and the plan it was handed.
fn composed(
    program: &GraphProgram,
    loose: &ArenaPlan,
    views: &BTreeMap<u32, u32>,
    steps: &[NodeStep],
) -> (CopyComposition, ArenaPlan) {
    let before = tight(program, loose, views, steps);
    (
        compose_copies(program, &before, views, steps, |_| true).unwrap(),
        before,
    )
}

/// The values of the site the other tests change one thing of: the input `[2, 6, 8]` (0), the
/// source a dispatch makes (1), a Slice of its last axis `[2, 6, 4]` (2), a Transpose of that,
/// `[2, 4, 6]` (3), and the output port (4).
fn site_values() -> Vec<(Vec<Dim>, Kind)> {
    vec![
        (s(&[2, 6, 8]), IN),
        (s(&[2, 6, 8]), AR),
        (s(&[2, 6, 4]), AR),
        (s(&[2, 4, 6]), AR),
        (s(&[2, 4, 6]), OUT),
    ]
}

fn site_nodes() -> Vec<GraphNode> {
    vec![
        other(&[0], 1),
        node(slice(2, 2, 6, 1), &[1], 2),
        node(transpose_op(&[0, 2, 1]), &[2], 3),
        other(&[3], 4),
    ]
}

/// **A copy read only by a copy goes**: the Transpose of a Slice reads the Slice's source through
/// the composed tables, the Slice's dispatch goes and its result has no place; the composed tables
/// name the element the two copies moved. Under one stored width for the source, the middle and
/// the result the site is made too.
///
/// **Mutations.** The reader left reading the middle, or the gone copy kept in the stated list: an
/// assertion fails.
#[test]
fn a_copy_read_only_by_a_copy_goes() {
    let (program, loose) = program_of(&site_values(), site_nodes());
    let first = copy_of(&slice(2, 2, 6, 1), &[vec![2, 6, 8]], None);
    let second = copy_of(&transpose_op(&[0, 2, 1]), &[vec![2, 6, 4]], None);
    let want = applied(&first, &[2, 6, 8], &second, &[2, 6, 4]);
    for widths in [BTreeMap::new(), BTreeMap::from([(1, 2), (2, 2), (3, 2)])] {
        let steps = list_of(&program, &widths);
        let (composition, before) = composed(&program, &loose, &BTreeMap::new(), &steps);
        assert_eq!(composition.gone, [1], "{widths:?}");
        let [copy] = composition.copies.as_slice() else {
            panic!("{:?}", composition.copies);
        };
        assert_eq!((copy.at, copy.source, copy.result), (2, 1, 3));
        assert_eq!(offsets(&whole(&copy.tables)), want);
        assert_eq!(composition.arena.locations[2], ValueLocation::Absorbed);
        assert!(composition.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
    }
}

/// **A Concat whose parts are copies of one source is one copy, and the copy behind it reads that
/// source too**: the estimator's cross-attention key, `[2, 5, 8]` split on its last axis, each half
/// unsqueezed (a view) to `[1, 2, 5, 4]`, joined on axis 0 and swapped on its last two axes, is one
/// copy at the Transpose's place; both Slices and both parts go. Without the Transpose the Concat
/// is one copy at its last part's place. Each copy's tables name the elements the chain moved.
///
/// **Mutations.** A part's constant kept on its own axis (the parts' tables then differ and do not
/// join), or the rule run once instead of again over what it made: the Transpose keeps its middle.
#[test]
fn a_concat_of_copies_of_one_source_is_one_copy() {
    for swapped in [false, true] {
        let mut values = vec![
            (s(&[2, 5, 8]), IN),
            (s(&[2, 5, 8]), AR),
            (s(&[2, 5, 4]), AR),
            (s(&[2, 5, 4]), AR),
            (s(&[1, 2, 5, 4]), AR),
            (s(&[1, 2, 5, 4]), AR),
            (s(&[2, 2, 5, 4]), AR),
        ];
        let mut nodes = vec![
            other(&[0], 1),
            node(slice(2, 0, 4, 1), &[1], 2),
            node(slice(2, 4, 8, 1), &[1], 3),
            node(GraphOp::Concat { axis: 0 }, &[4, 5], 6),
        ];
        let last: u32 = if swapped {
            values.push((s(&[2, 2, 4, 5]), AR));
            nodes.push(node(transpose_op(&[0, 1, 3, 2]), &[6], 7));
            7
        } else {
            6
        };
        values.push((values[last as usize].0.clone(), OUT));
        nodes.push(other(&[last], last + 1));
        let (program, loose) = program_of(&values, nodes);
        let views = BTreeMap::from([(4, 2), (5, 3)]);
        let steps = list_of(&program, &BTreeMap::new());
        let (composition, _) = composed(&program, &loose, &views, &steps);
        // steps: 0 the source, 1 and 2 the Slices, 3 and 4 the parts, 5 the Transpose
        let (gone, at): (&[usize], usize) = if swapped {
            (&[1, 2, 3, 4], 5)
        } else {
            (&[1, 2, 3], 4)
        };
        assert_eq!(composition.gone, gone, "swapped {swapped}");
        let [copy] = composition.copies.as_slice() else {
            panic!("{:?}", composition.copies);
        };
        assert_eq!((copy.at, copy.source), (at, 1));
        // element (p, b, t, d) of the Concat is the source's (b, t, 4 p + d)
        let joined: Vec<u64> = (0..2 * 2 * 5 * 4)
            .map(|element| {
                let [p, b, t, d] = coordinates(&[2, 2, 5, 4], element)[..] else {
                    unreachable!()
                };
                index_of(&[2, 5, 8], &[b, t, 4 * p + d])
            })
            .collect();
        let want: Vec<u64> = if swapped {
            (0..2 * 2 * 4 * 5)
                .map(|element| {
                    let [p, b, d, t] = coordinates(&[2, 2, 4, 5], element)[..] else {
                        unreachable!()
                    };
                    joined[index_of(&[2, 2, 5, 4], &[p, b, t, d]) as usize]
                })
                .collect()
        } else {
            joined
        };
        assert_eq!(offsets(&whole(&copy.tables)), want, "swapped {swapped}");
    }
}

/// **A middle value someone else reads stays**: the Slice's result read by another dispatch, named
/// by an output port, or read by another dispatch through a view of it; a Concat one of whose
/// operands no copy wrote; the site keeps its dispatches and the plan before.
///
/// **Mutation.** Readers counted without the views, the port's check dropped, or a Concat joined
/// over a part that is no copy: a case composes.
#[test]
fn a_middle_value_with_another_reader_stays() {
    let none = |program: &GraphProgram, loose: &ArenaPlan, views: &BTreeMap<u32, u32>| {
        let steps = list_of(program, &BTreeMap::new());
        let (composition, before) = composed(program, loose, views, &steps);
        assert!(composition.copies.is_empty() && composition.gone.is_empty());
        assert_eq!(composition.arena, before);
    };
    // another reader
    let mut values = site_values();
    values.push((s(&[2, 6, 4]), OUT));
    let mut nodes = site_nodes();
    nodes.push(other(&[2], 5));
    let (program, loose) = program_of(&values, nodes);
    none(&program, &loose, &BTreeMap::new());
    // an output port
    let (mut program, loose) = program_of(&site_values(), site_nodes());
    program.outputs.push(2);
    none(&program, &loose, &BTreeMap::new());
    // a view of it read by another dispatch
    let mut values = site_values();
    values.push((s(&[48]), AR));
    values.push((s(&[48]), OUT));
    let mut nodes = site_nodes();
    nodes.push(other(&[5], 6));
    let (program, loose) = program_of(&values, nodes);
    none(&program, &loose, &BTreeMap::from([(5, 2)]));
    // a Concat one of whose parts no copy wrote
    let values = vec![
        (s(&[2, 6]), IN),
        (s(&[2, 6]), AR),
        (s(&[2, 3]), AR),
        (s(&[2, 3]), AR),
        (s(&[4, 3]), AR),
        (s(&[4, 3]), OUT),
    ];
    let nodes = vec![
        other(&[0], 1),
        node(slice(1, 0, 3, 1), &[1], 2),
        other(&[1], 3),
        node(GraphOp::Concat { axis: 0 }, &[2, 3], 4),
        other(&[4], 5),
    ];
    let (program, loose) = program_of(&values, nodes);
    none(&program, &loose, &BTreeMap::new());
}

/// **What the rule may not read stays**: a source written again between the copy and its reader;
/// a middle stored at another width than its source or its result; a site the backend declines; a
/// reader that is a placed window (it would run as a dispatch where none ran, so the site would run
/// as many dispatches as it took out); and a site whose source, held to its reader's place, grows
/// the plan past the plan before. Each keeps its dispatches and the plan before.
///
/// **Mutations.** The writer in between not looked for, the widths not compared, `takes` not asked,
/// a placed copy counted as a dispatch, or the plan's bound dropped: a case composes.
#[test]
fn what_the_rule_may_not_read_stays() {
    let none = |program: &GraphProgram,
                loose: &ArenaPlan,
                steps: &[NodeStep],
                takes: &dyn Fn(&ComposedCopy) -> bool| {
        let before = tight(program, loose, &BTreeMap::new(), steps);
        let composition = compose_copies(program, &before, &BTreeMap::new(), steps, takes).unwrap();
        assert!(
            composition.copies.is_empty() && composition.gone.is_empty(),
            "{:?}",
            composition.gone
        );
        assert_eq!(composition.arena, before);
    };
    let all = |_: &ComposedCopy| true;
    // the source written between (the list planned loose: a value written twice has no tight plan)
    let mut values = site_values();
    values.push((s(&[2, 6, 8]), OUT));
    let mut nodes = site_nodes();
    nodes.insert(2, other(&[0], 1));
    nodes.push(other(&[1], 5));
    let (program, loose) = program_of(&values, nodes);
    let steps = list_of(&program, &BTreeMap::new());
    let composition = compose_copies(&program, &loose, &BTreeMap::new(), &steps, all).unwrap();
    assert!(composition.copies.is_empty() && composition.gone.is_empty());
    assert_eq!(composition.arena, loose);
    // a middle of another width than its source or its result
    let (program, loose) = program_of(&site_values(), site_nodes());
    for widths in [
        BTreeMap::from([(2, 2)]),
        BTreeMap::from([(1, 2), (2, 2)]),
        BTreeMap::from([(2, 2), (3, 2)]),
    ] {
        none(&program, &loose, &list_of(&program, &widths), &all);
    }
    // declined
    let steps = list_of(&program, &BTreeMap::new());
    none(&program, &loose, &steps, &|_| false);
    // a reader that was a placed window: the Transpose's last row
    let values = vec![
        (s(&[4, 8]), IN),
        (s(&[4, 8]), AR),
        (s(&[8, 4]), AR),
        (s(&[1, 4]), AR),
        (s(&[1, 4]), OUT),
    ];
    let nodes = vec![
        other(&[0], 1),
        node(transpose_op(&[1, 0]), &[1], 2),
        node(slice(0, 7, 8, 1), &[2], 3),
        other(&[3], 4),
    ];
    let (program, loose) = program_of(&values, nodes);
    let mut steps = list_of(&program, &BTreeMap::new());
    steps[2].step.copy = PlacedCopy::Window { source: 2, at: 112 };
    none(&program, &loose, &steps, &all);
    steps[2].step.copy = PlacedCopy::None;
    let (composition, _) = composed(&program, &loose, &BTreeMap::new(), &steps);
    assert_eq!(composition.gone, [1], "a reader that runs composes");
    // a source held to a late reader's place grows the plan: three values of 16 KiB live where two were
    let values = vec![
        (s(&[64, 64]), IN),
        (s(&[64, 64]), AR),
        (s(&[1, 64]), AR),
        (s(&[64, 64]), AR),
        (s(&[64, 64]), AR),
        (s(&[64, 1]), AR),
        (s(&[64, 64]), OUT),
    ];
    let nodes = vec![
        other(&[0], 1),
        node(slice(0, 0, 1, 1), &[1], 2),
        other(&[0], 3),
        other(&[3], 4),
        node(transpose_op(&[1, 0]), &[2], 5),
        other(&[4, 5], 6),
    ];
    let (program, loose) = program_of(&values, nodes);
    none(&program, &loose, &list_of(&program, &BTreeMap::new()), &all);
}

// ---- the real estimator ----------------------------------------------------------------------

/// What [`estimator`] answers: the program, the views its list does not run, the list (a Concat a
/// dispatch an operand) and the plan of the list as stated.
type Estimator = (GraphProgram, BTreeMap<u32, u32>, Vec<NodeStep>, ArenaPlan);

/// Supertonic-3's vector estimator at a latent of `latent` frames, admitted by NVIDIA's table and
/// folded; `None` where the file is not under the test models.
fn estimator(latent: u64) -> Option<Estimator> {
    use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
    let file = std::fs::read(tenta_test_models::path(
        "onnx/tts-supertonic-3/vector_estimator.onnx",
    ))
    .ok()?;
    let bindings = [
        ("batch_size", 1),
        ("text_length", 128),
        ("latent_length", latent),
    ]
    .iter()
    .map(|(name, extent)| ((*name).to_owned(), *extent))
    .collect();
    let mut construction =
        prepare_onnx_graph(&file, bindings, &OnnxGraphAllowance::DEFAULT).expect("a graph");
    build_onnx_graph(&mut construction).expect("built");
    let artifact = construction.result().expect("an artifact");
    let profile = artifact.profile().clone();
    let (head, _) = decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
        .expect("a head");
    let admitted = admit(
        profile.version,
        &head,
        &backend_realizations(NVIDIA_GRAPH_BACKEND_ID),
        1,
    )
    .expect("admitted");
    let program = fold_byte_ports(&admitted).expect("folded").program;
    let fused = fuse_views(&program).expect("a list");
    let run: std::collections::BTreeSet<usize> = fused
        .steps
        .iter()
        .filter_map(|step| match step {
            FusedStep::Node { node, .. } => Some(*node),
            FusedStep::PortCopy { .. } => None,
        })
        .collect();
    let mut views = BTreeMap::new();
    for (index, node) in program.nodes.iter().enumerate() {
        let view = matches!(
            node.op,
            GraphOp::Reshape
                | GraphOp::Squeeze { .. }
                | GraphOp::Unsqueeze { .. }
                | GraphOp::Identity
        );
        if view
            && !run.contains(&index)
            && let [source] = node.operands.as_slice()
        {
            let bytes = *views.get(source).unwrap_or(source);
            views.insert(node.result, bytes);
        }
    }
    let mut steps = Vec::new();
    for step in &fused.steps {
        let FusedStep::Node {
            node, reads, write, ..
        } = step
        else {
            continue;
        };
        let stated = |reads: Vec<u32>, part| NodeStep {
            step: PlacedStep {
                reads,
                write: Some(*write),
                copy: PlacedCopy::None,
                stored_width: None,
            },
            node: Some(*node),
            part,
        };
        if let GraphOp::Concat { .. } = program.nodes[*node].op {
            for (part, operand) in reads.iter().enumerate() {
                steps.push(stated(vec![*operand], Some(part)));
            }
        } else {
            steps.push(stated(reads.clone(), None));
        }
    }
    let before = tight(&program, &fused.arena, &views, &steps);
    Some((program, views, steps, before))
}

/// **The copy chains of Supertonic-3's vector estimator**, at 96 and 160 frames: 29 sites at each.
/// Eight Concats on a new first axis of the two halves of a Split (the cross attention's queries and
/// values) and four Concats on the last axis of the two windows of a Split's first axis (its
/// outputs) are one copy each; four keys' Concats of the same kind are one copy each and their
/// Transposes read the Splits' sources through them; the rotary's eight Transposes go into the two
/// halves that read each; one Tile goes into the swap behind it. 61 dispatches go and 33 copies
/// read the chains' sources, within the plan before. A file not under the test models is skipped
/// by name.
///
/// **Mutation.** The rule run once instead of again over what it made (the keys' swaps keep their
/// Concats), or Concat parts not joined: a count differs.
#[test]
fn the_estimators_copy_chains() {
    for latent in [96, 160] {
        let Some((program, views, steps, before)) = estimator(latent) else {
            eprintln!("skipped: the voice's estimator is not under the test models");
            return;
        };
        let composition = compose_copies(&program, &before, &views, &steps, |_| true).unwrap();
        let op_at = |at: usize| &program.nodes[steps[at].node.unwrap()].op;
        let count = |kind: fn(&GraphOp) -> bool| {
            composition
                .copies
                .iter()
                .filter(|copy| kind(op_at(copy.at)))
                .count()
        };
        let (concats, swaps, halves) = (
            count(|op| matches!(op, GraphOp::Concat { .. })),
            count(|op| matches!(op, GraphOp::Transpose { .. })),
            count(|op| matches!(op, GraphOp::Slice { .. })),
        );
        eprintln!(
            "latent {latent}: {} dispatches gone, {} copies ({concats} Concats, {swaps} Transposes, {halves} Slices), arena {} of {}",
            composition.gone.len(),
            composition.copies.len(),
            composition.arena.arena_bytes_per_seat,
            before.arena_bytes_per_seat
        );
        assert_eq!(
            (composition.gone.len(), composition.copies.len()),
            (61, 33),
            "latent {latent}"
        );
        assert_eq!((concats, swaps, halves), (12, 5, 16), "latent {latent}");
        assert!(composition.arena.arena_bytes_per_seat <= before.arena_bytes_per_seat);
    }
}
