// =============================================================================
// File: byte_graph.rs
// Description: The byte input given to an image model's graph: the edit of the model's protobuf keeps everything but the input port, puts the normalisation's four nodes first, and refuses what it cannot edit by name.
// Example: cargo test -p tenta-tensor-processors --test byte_graph
// =============================================================================

use tenta_tensor_processors::byte_graph::{BYTE_INPUT_OPSETS, BYTE_INPUT_PORT, with_byte_input};
use tenta_tensor_processors::normalise::{ChannelOrder, NormaliseSpec};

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

/// The fields of a message: number, wire type, and the payload of a length-delimited field or the value of a varint as bytes.
fn fields(bytes: &[u8]) -> Vec<(u64, u64, Vec<u8>)> {
    let mut at = 0;
    let mut out = Vec::new();
    while at < bytes.len() {
        let key = read_varint(bytes, &mut at);
        match key & 7 {
            0 => {
                let value = read_varint(bytes, &mut at);
                out.push((key >> 3, 0, value.to_le_bytes().to_vec()));
            }
            2 => {
                let length = read_varint(bytes, &mut at) as usize;
                out.push((key >> 3, 2, bytes[at..at + length].to_vec()));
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
        .filter(|(n, _, _)| *n == number)
        .map(|(_, _, payload)| payload)
        .collect()
}

fn one(message: &[u8], number: u64) -> Vec<u8> {
    let mut found = all(message, number);
    assert_eq!(found.len(), 1, "field {number}");
    found.remove(0)
}

fn number(message: &[u8], field: u64) -> u64 {
    u64::from_le_bytes(one(message, field).try_into().expect("a varint"))
}

/// A `ValueInfoProto` named `name`: a tensor of element type `element` and shape `[N, channels, H, 640]`.
fn image(name: &str, element: u64, channels: u64) -> Vec<u8> {
    let dim_param = |name: &str| ld(1, &ld(2, name.as_bytes()));
    let shape = [
        dim_param("N"),
        ld(1, &vi(1, channels)),
        dim_param("H"),
        ld(1, &vi(1, 640)),
    ]
    .concat();
    [
        ld(1, name.as_bytes()),
        ld(2, &ld(1, &[vi(1, element), ld(2, &shape)].concat())),
    ]
    .concat()
}

/// The fields of a graph: a `Conv` of `x` and the weight `w`, the weight, the inputs `inputs` and one output.
fn graph_of(inputs: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut graph = vec![
        ld(
            1,
            &[ld(1, b"x"), ld(1, b"w"), ld(2, b"y"), ld(4, b"Conv")].concat(),
        ),
        ld(2, b"g"),
        ld(
            5,
            &[
                vi(2, 1),
                ld(8, b"w"),
                ld(9, b"weight bytes that must survive"),
            ]
            .concat(),
        ),
    ];
    graph.extend(inputs.iter().map(|input| ld(11, input)));
    graph.push(ld(12, &image("y", 1, 8)));
    graph
}

fn model_of(graph: &[Vec<u8>], imports: &[(&[u8], u64)]) -> Vec<u8> {
    let imports: Vec<u8> = imports
        .iter()
        .flat_map(|(domain, version)| ld(8, &[ld(1, domain), vi(2, *version)].concat()))
        .collect();
    [vi(1, 8), imports, ld(7, &graph.concat())].concat()
}

/// A model at opset 11 whose graph reads the image `x` (`float`, three channels).
fn model() -> Vec<u8> {
    model_of(&graph_of(&[image("x", 1, 3)]), &[(b"", 11)])
}

const SPEC: NormaliseSpec = NormaliseSpec {
    divisor: 255.0,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    order: ChannelOrder::Rgb,
};

fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// **The edited model reads bytes and normalises them itself, and is otherwise the file.**
///
/// The input port is `uint8` under the edit's name with the shape the model's input had; the first four nodes are `Cast` (to `float`), `Div`
/// by the divisor, `Sub` of the mean and `Div` by the standard deviation, chained, the last giving the name the model's input had; the three
/// weights are `float` of shapes `[1, 1, 1, 1]` and `[1, 3, 1, 1]` holding the profile's constants bit for bit; the model's own node, weight,
/// output, name and every field of the model outside the graph are the file's bytes.
///
/// Mutations: leave the port `float`; put the four nodes after the model's; swap the mean and the standard deviation; divide before the cast's
/// result is named (a node reads a name no node gives); drop the model's weight: an assertion fails for each.
#[test]
fn the_byte_input_is_the_normalisation_as_the_graphs_first_nodes() {
    let original = model();
    let edited = with_byte_input(&original, &SPEC).expect("an image model");
    // outside the graph: the file's fields
    assert_eq!(number(&edited, 1), 8, "the IR version");
    assert_eq!(all(&edited, 8), all(&original, 8), "the operator sets");
    let graph = one(&edited, 7);
    let before = one(&original, 7);
    assert_eq!(one(&graph, 2), b"g");
    assert_eq!(all(&graph, 12), all(&before, 12), "the outputs");
    // the port
    let port = one(&graph, 11);
    assert_eq!(one(&port, 1), BYTE_INPUT_PORT.as_bytes());
    let tensor = one(&one(&port, 2), 1);
    assert_eq!(number(&tensor, 1), 2, "uint8");
    let had = one(&one(&one(&before, 11), 2), 1);
    assert_eq!(one(&tensor, 2), one(&had, 2), "the shape the input had");
    // the nodes
    let nodes = all(&graph, 1);
    assert_eq!(nodes.len(), 5);
    let read = |node: &[u8]| {
        (
            String::from_utf8(one(node, 4)).expect("an operator"),
            all(node, 1)
                .into_iter()
                .map(|name| String::from_utf8(name).expect("a name"))
                .collect::<Vec<_>>(),
            String::from_utf8(one(node, 2)).expect("a name"),
        )
    };
    let chain: Vec<_> = nodes.iter().map(|node| read(node)).collect();
    let names = |list: &[&str]| list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(chain[0].0, "Cast");
    assert_eq!(chain[0].1, names(&[BYTE_INPUT_PORT]));
    let to = one(&nodes[0], 5);
    assert_eq!(one(&to, 1), b"to");
    assert_eq!(
        (number(&to, 3), number(&to, 20)),
        (1, 2),
        "to float, an INT"
    );
    assert_eq!(chain[1].0, "Div");
    assert_eq!(chain[1].1, names(&[&chain[0].2, "tenta_image_divisor"]));
    assert_eq!(chain[2].0, "Sub");
    assert_eq!(chain[2].1, names(&[&chain[1].2, "tenta_image_mean"]));
    assert_eq!(chain[3].0, "Div");
    assert_eq!(chain[3].1, names(&[&chain[2].2, "tenta_image_std"]));
    assert_eq!(chain[3].2, "x", "the model's nodes read what they read");
    assert_eq!(nodes[4], all(&before, 1)[0], "the model's node");
    // the weights
    let weights = all(&graph, 5);
    assert_eq!(weights.len(), 4);
    assert_eq!(weights[0], all(&before, 5)[0], "the model's weight");
    let weight = |name: &str| {
        let found = weights
            .iter()
            .find(|w| one(w, 8) == name.as_bytes())
            .expect("a weight");
        assert_eq!(number(found, 2), 1, "float");
        (one(found, 1), floats(&one(found, 9)))
    };
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (dims, values) = weight("tenta_image_divisor");
    assert_eq!((dims, bits(&values)), (vec![1, 1, 1, 1], bits(&[255.0])));
    let (dims, values) = weight("tenta_image_mean");
    assert_eq!((dims, bits(&values)), (vec![1, 3, 1, 1], bits(&SPEC.mean)));
    let (dims, values) = weight("tenta_image_std");
    assert_eq!((dims, bits(&values)), (vec![1, 3, 1, 1], bits(&SPEC.std)));
}

/// **The four nodes are the normalise stage's definition**: evaluated in binary32 in their order on every byte and channel, they give the
/// value the stage's own function gives, bit for bit, for each served profile's constants.
///
/// Mutation: write the nodes as `(p − mean) / std / divisor`, or the mean of another channel: a value differs.
#[test]
fn the_nodes_compute_the_stages_values() {
    use tenta_tensor_processors::normalise::normalise;
    use tenta_tensor_processors::profile::{PPOCR_DET, SCRFD, YOLO_POSE, YOLOX, YUNET};
    for profile in [&PPOCR_DET, &SCRFD, &YOLO_POSE, &YOLOX, &YUNET] {
        let spec = profile.normalise;
        let graph = one(
            &with_byte_input(&model(), &spec).expect("an image model"),
            7,
        );
        let weights = all(&graph, 5);
        let weight = |name: &str| {
            floats(&one(
                weights
                    .iter()
                    .find(|w| one(w, 8) == name.as_bytes())
                    .expect("a weight"),
                9,
            ))
        };
        let (divisor, mean, std) = (
            weight("tenta_image_divisor"),
            weight("tenta_image_mean"),
            weight("tenta_image_std"),
        );
        // a canvas of 256 pixels whose three channels are the byte, in the profile's own order
        let canvas: Vec<u8> = (0..=255_u8).flat_map(|byte| [byte; 3]).collect();
        let stage = floats(&normalise(&canvas, spec.order, 16, 16, &spec).expect("a canvas"));
        for channel in 0..3 {
            for byte in 0..256_usize {
                let value = ((byte as f32 / divisor[0]) - mean[channel]) / std[channel];
                assert_eq!(
                    value.to_bits(),
                    stage[channel * 256 + byte].to_bits(),
                    "{} channel {channel} byte {byte}",
                    profile.name
                );
            }
        }
    }
}

/// **What the edit cannot do it refuses by name, and edits nothing.**
///
/// Mutations: accept any opset; take the first of two inputs; accept a one-channel or a non-float input; ignore a taken name: a row fails.
#[test]
fn a_model_the_edit_does_not_fit_is_refused_by_name() {
    let refused = |model: &[u8]| with_byte_input(model, &SPEC).expect_err("refused").rule();
    let x = || image("x", 1, 3);
    for opset in [1, 9, 10, 20, 21] {
        assert!(!BYTE_INPUT_OPSETS.contains(&opset));
        assert_eq!(
            refused(&model_of(&graph_of(&[x()]), &[(b"", opset)])),
            "ByteGraphOpset",
            "opset {opset}"
        );
    }
    for opset in BYTE_INPUT_OPSETS {
        assert!(with_byte_input(&model_of(&graph_of(&[x()]), &[(b"", opset)]), &SPEC).is_ok());
    }
    assert_eq!(refused(&model_of(&graph_of(&[x()]), &[])), "ByteGraphOpset");
    assert_eq!(
        refused(&model_of(&graph_of(&[x()]), &[(b"com.example", 11)])),
        "ByteGraphOpset",
        "another domain's operator set alone"
    );
    assert_eq!(refused(b"\xff\xff\xff"), "ByteGraph", "not a model");
    assert_eq!(refused(&vi(1, 8)), "ByteGraphOpset", "no operator set");
    let at_11 = |graph: &[Vec<u8>]| model_of(graph, &[(b"", 11)]);
    assert_eq!(refused(&at_11(&graph_of(&[]))), "ByteGraph", "no input");
    assert_eq!(
        refused(&at_11(&graph_of(&[x(), image("z", 1, 3)]))),
        "ByteGraph",
        "two inputs"
    );
    assert_eq!(
        refused(&at_11(&graph_of(&[image("x", 1, 1)]))),
        "ByteGraph",
        "one channel"
    );
    assert_eq!(
        refused(&at_11(&graph_of(&[image("x", 7, 3)]))),
        "ByteGraph",
        "an int64 input"
    );
    assert_eq!(
        refused(&at_11(&graph_of(&[image("tenta_image_mean", 1, 3)]))),
        "ByteGraph",
        "a name of the edit is the input's"
    );
    let mut taken = graph_of(&[x()]);
    taken.push(ld(
        1,
        &[ld(1, b"y"), ld(2, b"tenta_image_scaled"), ld(4, b"Relu")].concat(),
    ));
    assert_eq!(
        refused(&at_11(&taken)),
        "ByteGraph",
        "a name of the edit is a node's"
    );
    // a weight an early exporter lists among the inputs is no port
    let listed = graph_of(&[x(), image("w", 1, 3)]);
    assert!(with_byte_input(&at_11(&listed), &SPEC).is_ok());
}
