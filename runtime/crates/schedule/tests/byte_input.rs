// =============================================================================
// File: byte_input.rs
// Description: The planner's fold of an input port of bytes and its table, device-free (the ADR-0045 amendment of 2026-11-30, the byte input): which nodes fold, what the folded program reads, what a table holds and what is refused.
// Example: cargo test -p tenta-schedule --test byte_input
// =============================================================================

use std::collections::BTreeMap;
use tenta_schedule::byte_input::{
    BYTE_CHAIN_CAP, BYTE_PORT_DTYPE, ByteArithmetic, BytePort, ByteStep, TABLE_DTYPE, byte_table,
    fold_byte_ports,
};
use tenta_schedule::graph::{Dim, GraphNode, GraphOp, GraphProgram, GraphRefusal};

fn dims(extents: &[u64]) -> Vec<Dim> {
    extents.iter().map(|e| Dim::Static(*e)).collect()
}

fn node(op: GraphOp, operands: &[u32], result: u32) -> GraphNode {
    GraphNode {
        op,
        dtype: TABLE_DTYPE,
        operands: operands.to_vec(),
        result,
    }
}

const CAST: GraphOp = GraphOp::Cast {
    from: BYTE_PORT_DTYPE,
    to: TABLE_DTYPE,
};

/// A detector's first nodes: value 0 the port of bytes `[1, 3, 4, 4]`; weights 1 (one value), 2 and 3 (`[1, 3, 1, 1]`) and 4
/// (`[1, 1, 4, 4]`, a value a pixel); results 5 to 9, all of the port's dimensions, and 10; `Cast -> Div -> Sub -> Div -> Relu`,
/// the Relu's result the output port.
fn detector() -> GraphProgram {
    let plane = [1_u64, 3, 4, 4];
    let mut value_dims = vec![
        dims(&plane),
        dims(&[1, 1, 1, 1]),
        dims(&[1, 3, 1, 1]),
        dims(&[1, 3, 1, 1]),
        dims(&[1, 1, 4, 4]),
    ];
    value_dims.extend((5..=10).map(|_| dims(&plane)));
    let mut dtypes = vec![TABLE_DTYPE; value_dims.len()];
    dtypes[0] = BYTE_PORT_DTYPE;
    GraphProgram {
        input_count: 1,
        weight_count: 4,
        dtypes,
        dims: value_dims,
        expressions: Vec::new(),
        nodes: vec![
            node(CAST, &[0], 5),
            node(GraphOp::Div, &[5, 1], 6),
            node(GraphOp::Sub, &[6, 2], 7),
            node(GraphOp::Div, &[7, 3], 8),
            node(GraphOp::Relu, &[8], 9),
        ],
        outputs: vec![9],
        input_symbols: vec![vec![0; 4]],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 7,
    }
}

fn step(arithmetic: ByteArithmetic, constant: u32, stream_first: bool) -> ByteStep {
    ByteStep {
        arithmetic,
        constant,
        stream_first,
    }
}

/// **A port of bytes folds with the chain behind its `Cast`**: the port is `f32` in the folded program, the four nodes are gone
/// and the node that read the chain's result reads the port; nothing else of the program moves.
///
/// **Mutation.** Keep the folded nodes, leave the reader on the chain's result, leave the port a byte, or stop the chain after
/// its first node: an assertion fails.
#[test]
fn a_port_of_bytes_folds_with_the_chain_behind_its_cast() {
    let program = detector();
    let fold = fold_byte_ports(&program).expect("the port folds");
    assert_eq!(
        fold.ports,
        [BytePort {
            port: 0,
            channels: 3,
            steps: vec![
                step(ByteArithmetic::Div, 1, true),
                step(ByteArithmetic::Sub, 2, true),
                step(ByteArithmetic::Div, 3, true),
            ],
        }]
    );
    let mut expected = program.clone();
    expected.dtypes[0] = TABLE_DTYPE;
    expected.nodes = vec![node(GraphOp::Relu, &[0], 9)];
    assert_eq!(fold.program, expected);
    // a chain whose last result is the output port: the port is the output
    let mut ends = detector();
    ends.nodes.pop();
    ends.outputs = vec![8];
    let fold = fold_byte_ports(&ends).expect("the port folds");
    assert_eq!(fold.ports[0].steps.len(), 3);
    assert!(fold.program.nodes.is_empty());
    assert_eq!(fold.program.outputs, [0]);
    // a program with no port of bytes comes back as it is
    let mut float = detector();
    float.dtypes[0] = TABLE_DTYPE;
    float.nodes.remove(0);
    float.nodes[0].operands = vec![0, 1];
    let fold = fold_byte_ports(&float).expect("nothing to fold");
    assert!(fold.ports.is_empty());
    assert_eq!(fold.program, float);
    // and a port of bytes no node reads is left a byte
    let mut unread = detector();
    unread.input_count = 2;
    unread.weight_count = 3;
    unread.dtypes[1] = BYTE_PORT_DTYPE;
    unread.nodes = vec![
        node(CAST, &[0], 5),
        node(GraphOp::Sub, &[5, 2], 7),
        node(GraphOp::Relu, &[7], 9),
    ];
    unread.input_symbols = vec![vec![0; 4]; 2];
    let fold = fold_byte_ports(&unread).expect("the read port folds");
    assert_eq!(fold.ports.len(), 1);
    assert_eq!(fold.program.dtypes[..2], [TABLE_DTYPE, BYTE_PORT_DTYPE]);
}

/// **The chain ends where a table could not hold what follows**: at a result an output port names, at a result two nodes read,
/// at an operand that is not a constant of one value or a value a channel, at a node that is no sum, difference, product or
/// quotient, and at the cap. What is left reads the port.
///
/// **Mutation.** Fold through an output port's value, through a result with a second reader, through a constant a pixel, or
/// past the cap: an assertion fails.
#[test]
fn the_chain_ends_where_a_table_could_not_hold_what_follows() {
    let folded = |program: &GraphProgram| fold_byte_ports(program).expect("the port folds");
    // an output port names the first quotient
    let mut named = detector();
    named.outputs = vec![9, 6];
    let fold = folded(&named);
    assert_eq!(fold.ports[0].steps, [step(ByteArithmetic::Div, 1, true)]);
    assert_eq!(fold.program.outputs, [9, 0]);
    assert_eq!(fold.program.nodes[0], node(GraphOp::Sub, &[0, 2], 7));
    assert_eq!(fold.program.nodes.len(), 3);
    // a second node reads the first quotient
    let mut read_twice = detector();
    read_twice.nodes.push(node(GraphOp::Relu, &[6], 10));
    let fold = folded(&read_twice);
    assert_eq!(fold.ports[0].steps.len(), 1);
    assert_eq!(fold.program.nodes[3], node(GraphOp::Relu, &[0], 10));
    // the difference reads a value a pixel
    let mut pixel = detector();
    pixel.nodes[2].operands = vec![6, 4];
    let fold = folded(&pixel);
    assert_eq!(fold.ports[0].steps.len(), 1);
    assert_eq!(fold.program.nodes[0], node(GraphOp::Sub, &[0, 4], 7));
    // a constant of the channel count on another axis is a value a pixel too
    let mut other_axis = detector();
    other_axis.dims[2] = dims(&[3, 1]);
    assert_eq!(folded(&other_axis).ports[0].steps.len(), 1);
    // a constant aligned from the right: `[3, 1, 1]` is a value a channel
    let mut aligned = detector();
    aligned.dims[2] = dims(&[3, 1, 1]);
    assert_eq!(folded(&aligned).ports[0].steps.len(), 3);
    // an operand that is no weight, and the stream on both sides
    let mut squared = detector();
    squared.nodes[1] = node(GraphOp::Mul, &[5, 5], 6);
    let fold = folded(&squared);
    assert!(fold.ports[0].steps.is_empty());
    assert_eq!(fold.program.nodes[0], node(GraphOp::Mul, &[0, 0], 6));
    // a node that is none of the four
    let mut rectified = detector();
    rectified.nodes[1] = node(GraphOp::Relu, &[5], 6);
    assert!(folded(&rectified).ports[0].steps.is_empty());
    // the stream as the second operand keeps its place
    let mut reversed = detector();
    reversed.nodes[2].operands = vec![2, 6];
    assert_eq!(
        folded(&reversed).ports[0].steps[1],
        step(ByteArithmetic::Sub, 2, false)
    );
    // the cap: a chain of sums longer than a table holds
    let mut long = detector();
    let count = BYTE_CHAIN_CAP as u32 + 3;
    long.dims.truncate(5);
    long.dims.extend((0..=count).map(|_| dims(&[1, 3, 4, 4])));
    long.dtypes = vec![TABLE_DTYPE; long.dims.len()];
    long.dtypes[0] = BYTE_PORT_DTYPE;
    long.nodes = vec![node(CAST, &[0], 5)];
    long.nodes
        .extend((0..count).map(|k| node(GraphOp::Add, &[5 + k, 2], 6 + k)));
    long.outputs = vec![5 + count];
    let fold = folded(&long);
    assert_eq!(fold.ports[0].steps.len(), BYTE_CHAIN_CAP);
    assert_eq!(fold.program.nodes.len(), 3);
    assert_eq!(fold.program.nodes[0].operands, [0, 2]);
}

/// **A port of bytes that does not fold is refused by the port**: read by a node that is no `Cast` to `f32`, read by two nodes,
/// named by an output port, or with no static channel count.
///
/// **Mutation.** Fold a port another node reads beside the `Cast`, a port an output names, or a `Cast` to the byte: an
/// assertion fails.
#[test]
fn a_port_of_bytes_that_does_not_fold_is_refused_by_the_port() {
    let refused = |program: &GraphProgram| {
        assert_eq!(
            fold_byte_ports(program).err(),
            Some(GraphRefusal::PortDtype { port: 0 })
        );
    };
    let mut no_cast = detector();
    no_cast.nodes[0] = node(GraphOp::Relu, &[0], 5);
    refused(&no_cast);
    let mut to_byte = detector();
    to_byte.nodes[0].op = GraphOp::Cast {
        from: BYTE_PORT_DTYPE,
        to: BYTE_PORT_DTYPE,
    };
    refused(&to_byte);
    let mut two_readers = detector();
    two_readers.nodes.push(node(CAST, &[0], 10));
    refused(&two_readers);
    let mut named = detector();
    named.outputs = vec![9, 0];
    refused(&named);
    let mut symbolic = detector();
    symbolic.dims[0][1] = Dim::Expr(0);
    refused(&symbolic);
    let mut flat = detector();
    flat.dims[0] = dims(&[48]);
    refused(&flat);
}

/// **A table holds the nodes' arithmetic for every byte of every channel**, in the nodes' order and operand order, each
/// operation rounded: PP-OCR detection's constants give `((b / 255) - mean[c]) / std[c]` bit for bit, a `Cast` alone the
/// byte's value, and a stream that is a node's second operand is its second operand.
///
/// **Mutation.** Read another channel's constant, swap a step's operands, run the steps in another order, or fuse the
/// difference into the quotient: an assertion fails.
#[test]
fn a_table_holds_the_nodes_arithmetic_for_every_byte_of_every_channel() {
    let fold = fold_byte_ports(&detector()).expect("the port folds");
    let (mean, std) = ([0.485_f32, 0.456, 0.406], [0.229_f32, 0.224, 0.225]);
    let constants = |value: u32| match value {
        1 => Some(vec![255.0_f32]),
        2 => Some(mean.to_vec()),
        3 => Some(std.to_vec()),
        _ => None,
    };
    let table = byte_table(&fold.ports[0], constants).expect("a table");
    assert_eq!(table.len(), 3 * 256);
    for channel in 0..3 {
        for byte in 0..=u8::MAX {
            let expected = ((f32::from(byte) / 255.0) - mean[channel]) / std[channel];
            assert_eq!(
                table[channel * 256 + usize::from(byte)].to_bits(),
                expected.to_bits(),
                "channel {channel} byte {byte}"
            );
        }
    }
    // the three channels differ, so a table that read one channel's constants for all is seen
    assert_ne!(table[10].to_bits(), table[256 + 10].to_bits());
    assert_ne!(table[256 + 10].to_bits(), table[512 + 10].to_bits());
    // a Cast alone
    let cast = BytePort {
        port: 0,
        channels: 2,
        steps: Vec::new(),
    };
    let identity = byte_table(&cast, |_| None).expect("a table");
    assert_eq!(identity.len(), 512);
    assert!((0..512).all(|k| identity[k].to_bits() == ((k % 256) as f32).to_bits()));
    // the stream as the second operand: `c - x` and `c / x`
    let reversed = BytePort {
        port: 0,
        channels: 1,
        steps: vec![
            step(ByteArithmetic::Sub, 1, false),
            step(ByteArithmetic::Div, 2, false),
            step(ByteArithmetic::Mul, 3, true),
            step(ByteArithmetic::Add, 1, true),
        ],
    };
    let values = |value: u32| Some(vec![[0.0, 300.5_f32, 7.0, 0.1][value as usize]]);
    let table = byte_table(&reversed, values).expect("a table");
    for byte in 0..=u8::MAX {
        let expected = (7.0_f32 / (300.5_f32 - f32::from(byte))) * 0.1_f32 + 300.5_f32;
        assert_eq!(table[usize::from(byte)].to_bits(), expected.to_bits());
    }
    // a constant that is missing, or holds neither one value nor a value a channel
    assert!(byte_table(&fold.ports[0], |_| None).is_none());
    let short = |value: u32| {
        constants(value).map(|mut values| {
            if value == 2 {
                values.pop();
            }
            values
        })
    };
    assert!(byte_table(&fold.ports[0], short).is_none());
}

/// **A backend's table takes a port of bytes where the backend has the lookup kernel, and nowhere else** (decision 6): AMD's
/// row, NVIDIA's and the Apple GPU's add the byte to the ports of the shared GPU table and change nothing else of it; every
/// other backend admits by the shared table, which refuses the port.
///
/// **Mutation.** Give every backend the row, or take AMD's, NVIDIA's or the Apple GPU's away: an assertion fails.
#[test]
fn a_backend_takes_a_port_of_bytes_by_its_own_row() {
    use tenta_schedule::graph::{
        AMD_QUEUE_BACKEND_ID, GPU_F32_REALIZATIONS, NVIDIA_GRAPH_BACKEND_ID, backend_realizations,
    };
    for takes in [AMD_QUEUE_BACKEND_ID, NVIDIA_GRAPH_BACKEND_ID, "apple-gpu"] {
        let row = backend_realizations(takes);
        assert_eq!(row.port_dtypes, [66, 98, 100], "{takes}");
        assert_eq!(row.weight_dtypes, GPU_F32_REALIZATIONS.weight_dtypes);
        assert_eq!(row.entries.len(), GPU_F32_REALIZATIONS.entries.len());
        // the profile is the row's own word (the linear Resize's table, held by `onnx_graph_program`)
        assert!(row.profile >= GPU_F32_REALIZATIONS.profile);
    }
    for other in ["nvidia-sm86", "cpu", ""] {
        assert_eq!(
            backend_realizations(other).port_dtypes,
            GPU_F32_REALIZATIONS.port_dtypes,
            "{other}"
        );
    }
    assert!(!GPU_F32_REALIZATIONS.port_dtypes.contains(&100));
}
