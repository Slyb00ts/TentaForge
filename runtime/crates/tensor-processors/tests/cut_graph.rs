// =============================================================================
// File: cut_graph.rs
// Description: A profile's cut of a model's graph keeps the nodes between the named input value and the named outputs, in the file's order, with what they read, and refuses a cut that does not part them.
// Example: cargo test -p tenta-tensor-processors --test cut_graph
// =============================================================================

use tenta_tensor_processors::PortSpec;
use tenta_tensor_processors::cut_graph::{GraphCut, with_cut};

fn varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

fn ld(number: u64, payload: &[u8]) -> Vec<u8> {
    [
        varint(number << 3 | 2),
        varint(payload.len() as u64),
        payload.to_vec(),
    ]
    .concat()
}

fn vi(number: u64, value: u64) -> Vec<u8> {
    [varint(number << 3), varint(value)].concat()
}

fn read_varint(bytes: &[u8], at: &mut usize) -> u64 {
    let (mut value, mut shift) = (0_u64, 0);
    loop {
        let byte = bytes[*at];
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return value;
        }
        shift += 7;
    }
}

/// The fields of a message: number and the payload of a length-delimited field (a varint's value as its bytes).
fn fields(bytes: &[u8]) -> Vec<(u64, Vec<u8>)> {
    let mut at = 0;
    let mut out = Vec::new();
    while at < bytes.len() {
        let key = read_varint(bytes, &mut at);
        match key & 7 {
            0 => {
                let value = read_varint(bytes, &mut at);
                out.push((key >> 3, value.to_le_bytes().to_vec()));
            }
            2 => {
                let length = read_varint(bytes, &mut at) as usize;
                out.push((key >> 3, bytes[at..at + length].to_vec()));
                at += length;
            }
            wire => panic!("wire type {wire}"),
        }
    }
    out
}

fn all(message: &[u8], number: u64) -> Vec<Vec<u8>> {
    fields(message)
        .into_iter()
        .filter(|(n, _)| *n == number)
        .map(|(_, payload)| payload)
        .collect()
}

fn one(message: &[u8], number: u64) -> Vec<u8> {
    let mut found = all(message, number);
    assert_eq!(found.len(), 1, "field {number}");
    found.remove(0)
}

/// A node `op` reading `inputs`, writing `outputs`.
fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for input in inputs {
        out.extend(ld(1, input.as_bytes()));
    }
    for output in outputs {
        out.extend(ld(2, output.as_bytes()));
    }
    out.extend(ld(4, op.as_bytes()));
    ld(1, &out)
}

/// A weight `name` holding `raw`.
fn weight(name: &str, raw: &[u8]) -> Vec<u8> {
    ld(5, &[vi(2, 1), ld(8, name.as_bytes()), ld(9, raw)].concat())
}

/// A declared value (`kind` 11 an input, 12 an output, 13 a value) named `name`, an `int32` tensor of one dimension.
fn declared(kind: u64, name: &str) -> Vec<u8> {
    let tensor = [vi(1, 6), ld(2, &ld(1, &vi(1, 4)))].concat();
    ld(
        kind,
        &[ld(1, name.as_bytes()), ld(2, &ld(1, &tensor))].concat(),
    )
}

/// An export shaped like MoveNet's: an integer input stage (`Cast`, `Mul` by a weight, `Transpose`) to `t`, a network (`Conv` of `t` by `w`
/// to `c`, `Relu` to `r`, a second `Conv` of `r` by `w` to `h`, a `Sigmoid` of `c` to `s`), a branch the cut never reaches (`Neg` of `w` to
/// `dead`) and a decode (`ArgMax` of `h` to `pick`, `GatherND` of `s` by `pick` to `out`).
fn export() -> Vec<u8> {
    let graph = [
        node("Cast", &["image"], &["cast"]),
        node("Mul", &["cast", "half"], &["scaled"]),
        node("Transpose", &["scaled"], &["t"]),
        node("Conv", &["t", "w", ""], &["c"]),
        node("Neg", &["w"], &["dead"]),
        node("Relu", &["c"], &["r"]),
        node("Conv", &["r", "w"], &["h"]),
        node("Sigmoid", &["c"], &["s"]),
        node("ArgMax", &["h"], &["pick"]),
        node("GatherND", &["s", "pick"], &["out"]),
        node("Add", &["t", "image"], &["mixed"]),
        ld(2, b"g"),
        weight("half", b"half's bytes"),
        weight("w", b"the convolution's bytes that must survive"),
        weight("unread", b"a weight nothing kept reads"),
        declared(11, "image"),
        declared(13, "c"),
        declared(13, "cast"),
        declared(13, "h"),
        declared(12, "out"),
    ]
    .concat();
    [
        vi(1, 6),
        ld(8, &[ld(1, b""), vi(2, 11)].concat()),
        ld(7, &graph),
    ]
    .concat()
}

const fn port(name: &'static str, dims: &'static [u64]) -> PortSpec {
    PortSpec { name, dims }
}

const OUTPUTS: [PortSpec; 2] = [port("h", &[1, 2, 4, 4]), port("s", &[1, 3, 4, 4])];

const CUT: GraphCut = GraphCut {
    sources: &[[7; 32]],
    input: port("t", &[1, 3, 8, 8]),
    outputs: &OUTPUTS,
};

fn names(graph: &[u8], kind: u64) -> Vec<String> {
    all(graph, kind)
        .iter()
        .map(|field| String::from_utf8(one(field, 1)).expect("a name"))
        .collect()
}

/// `(name, element, dims)` of a declared port.
fn port_of(field: &[u8]) -> (String, u64, Vec<u64>) {
    let tensor = one(&one(field, 2), 1);
    let element = u64::from_le_bytes(one(&tensor, 1).try_into().expect("a varint"));
    let dims = all(&one(&tensor, 2), 1)
        .iter()
        .map(|dim| u64::from_le_bytes(one(dim, 1).try_into().expect("a varint")))
        .collect();
    (
        String::from_utf8(one(field, 1)).expect("a name"),
        element,
        dims,
    )
}

/// **The cut keeps the nodes the outputs are computed from, up to the input value, as the file wrote them.**
///
/// The kept nodes are the three of the network, in the file's order, each byte for byte the file's (an omitted optional input included);
/// the input stage, the decode and the unreached branch are gone. The weights the kept nodes read stay, the others go. The input port is
/// the cut's value, the outputs the cut's in its order, each `float` of the cut's dimensions; a declared value stays only where a kept node
/// writes it and it is no port. Every field outside the graph, and the graph's name, are the file's.
///
/// Mutations: keep every node; keep the nodes in walk order; keep every weight; declare the outputs in reverse; keep the model's old input
/// or output; drop the declared values: an assertion fails for each.
#[test]
fn the_cut_keeps_the_nodes_between_its_input_and_its_outputs() {
    let original = export();
    let cut = with_cut(&original, &CUT).expect("a cut that parts the network");
    assert_eq!(all(&cut, 1), all(&original, 1), "the IR version");
    assert_eq!(all(&cut, 8), all(&original, 8), "the operator sets");
    let graph = one(&cut, 7);
    let before = one(&original, 7);
    assert_eq!(one(&graph, 2), b"g");
    let kept = all(&graph, 1);
    let file = all(&before, 1);
    assert_eq!(
        kept,
        [
            file[3].clone(),
            file[5].clone(),
            file[6].clone(),
            file[7].clone()
        ]
    );
    let weights: Vec<String> = all(&graph, 5)
        .iter()
        .map(|field| String::from_utf8(one(field, 8)).expect("a name"))
        .collect();
    assert_eq!(weights, ["w"]);
    assert_eq!(all(&graph, 5)[0], all(&before, 5)[1], "the weight's bytes");
    let inputs = all(&graph, 11);
    assert_eq!(inputs.len(), 1);
    assert_eq!(port_of(&inputs[0]), ("t".to_owned(), 1, vec![1, 3, 8, 8]));
    let outputs: Vec<_> = all(&graph, 12).iter().map(|field| port_of(field)).collect();
    assert_eq!(
        outputs,
        [
            ("h".to_owned(), 1, vec![1, 2, 4, 4]),
            ("s".to_owned(), 1, vec![1, 3, 4, 4]),
        ]
    );
    assert_eq!(names(&graph, 13), ["c"], "a kept node's value, no port");
}

/// **An output that reaches no input value through the kept nodes, and a value no node writes, are refused by name.**
///
/// The cut is refused where an output is the model's own input stage's (it reads the model's input port), where a kept node reads
/// the model's input beside the cut's input value, where an output is the input value itself, where a name is written by no node
/// (a weight or the model's own input named as the input value included), where the cut names no output, and for bytes that are no
/// model. An output that is computed from the input value only beside a weight is admitted.
///
/// Mutations: admit an output that reads the model's input; admit an input no node writes; admit an output the input value does not
/// reach (one computed from weights alone): an assertion fails for each.
#[test]
fn a_cut_that_does_not_part_the_network_is_refused() {
    let refused = |cut: &GraphCut| with_cut(&export(), cut).map(|_| ()).map_err(|r| r.rule());
    let with = |input: PortSpec, outputs: &'static [PortSpec]| GraphCut {
        sources: &[],
        input,
        outputs,
    };
    const STAGE: [PortSpec; 1] = [port("scaled", &[1])];
    const ITSELF: [PortSpec; 1] = [port("t", &[1])];
    const NOWHERE: [PortSpec; 1] = [port("missing", &[1])];
    const UNREACHED: [PortSpec; 1] = [port("dead", &[1])];
    const BESIDE: [PortSpec; 1] = [port("out", &[1])];
    const MIXED: [PortSpec; 1] = [port("mixed", &[1])];
    let input = port("t", &[1, 3, 8, 8]);
    assert_eq!(
        refused(&with(input, &STAGE)),
        Err("CutGraph"),
        "the input stage"
    );
    assert_eq!(
        refused(&with(input, &ITSELF)),
        Err("CutGraph"),
        "the input itself"
    );
    assert_eq!(
        refused(&with(input, &NOWHERE)),
        Err("CutGraph"),
        "no writer"
    );
    assert_eq!(
        refused(&with(input, &UNREACHED)),
        Err("CutGraph"),
        "weights alone"
    );
    assert_eq!(refused(&with(input, &[])), Err("CutGraph"), "no output");
    assert_eq!(
        refused(&with(input, &MIXED)),
        Err("CutGraph"),
        "a kept node reads the model's input beside the cut's"
    );
    assert_eq!(
        refused(&with(port("w", &[1]), &UNREACHED)),
        Err("CutGraph"),
        "a weight as the input value"
    );
    assert_eq!(
        refused(&with(port("image", &[1]), &BESIDE)),
        Err("CutGraph"),
        "the model's own input as the input value"
    );
    assert_eq!(
        refused(&with(port("nothing", &[1]), &OUTPUTS)),
        Err("CutGraph"),
        "an input no node writes"
    );
    // the decode reads the network and nothing outside it: a cut through it is a cut
    assert_eq!(refused(&with(input, &BESIDE)), Ok(()));
    assert_eq!(
        with_cut(b"\xff\xff not a model", &CUT)
            .map(|_| ())
            .map_err(|r| r.rule()),
        Err("CutGraph")
    );
}
