// =============================================================================
// File: pick_graph.rs
// Description: The device pick appended to the recognizer's graph: the edit of the model's protobuf keeps everything but the output, and the pinned recognition file with its pick has the pinned digest.
// Example: cargo test -p tenta-tensor-processors --test pick_graph
// =============================================================================

use sha2::{Digest, Sha256};
use tenta_tensor_processors::graph_classes::GRAPH_CLASSES;
use tenta_tensor_processors::pick_graph::with_device_pick;
use tenta_tensor_processors::structure::{GraphStructure, recognise};
use tenta_tensor_processors::{PPOCR_REC_CLASS, PPOCR_REC_PICK_STRUCTURE};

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

/// A model whose graph has one node, a weight (an initializer) and two outputs, `keep` and `fetch_name_0` (shape `[N, T, 7]`).
fn model() -> Vec<u8> {
    model_with(&[(b"", 11)])
}

/// [`model`] importing the operator sets `imports` (domain, version).
fn model_with(imports: &[(&[u8], u64)]) -> Vec<u8> {
    let dim_param = |name: &str| ld(1, &ld(2, name.as_bytes()));
    let shape = [dim_param("N"), dim_param("T"), ld(1, &vi(1, 7))].concat();
    let info = |name: &str| {
        ld(
            12,
            &[
                ld(1, name.as_bytes()),
                ld(2, &ld(1, &[vi(1, 1), ld(2, &shape)].concat())),
            ]
            .concat(),
        )
    };
    let graph = [
        ld(
            1,
            &[ld(1, b"x"), ld(2, b"fetch_name_0"), ld(4, b"Softmax")].concat(),
        ),
        ld(2, b"g"),
        ld(5, b"initializer bytes that must survive"),
        info("keep"),
        info("fetch_name_0"),
    ]
    .concat();
    let imports: Vec<u8> = imports
        .iter()
        .flat_map(|(domain, version)| ld(8, &[ld(1, domain), vi(2, *version)].concat()))
        .collect();
    [vi(1, 6), imports, ld(7, &graph)].concat()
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

/// The top-level fields of a protobuf message: `(number, payload)` of its length-delimited fields (a varint field has an empty payload).
fn fields(bytes: &[u8]) -> Vec<(u64, Vec<u8>)> {
    let (mut at, mut out) = (0, Vec::new());
    while at < bytes.len() {
        let key = read_varint(bytes, &mut at);
        if key & 7 == 0 {
            read_varint(bytes, &mut at);
            out.push((key >> 3, Vec::new()));
        } else {
            assert_eq!(key & 7, 2);
            let length = read_varint(bytes, &mut at) as usize;
            out.push((key >> 3, bytes[at..at + length].to_vec()));
            at += length;
        }
    }
    out
}

fn graph(model: &[u8]) -> Vec<(u64, Vec<u8>)> {
    let (_, graph) = fields(model).into_iter().find(|(n, _)| *n == 7).unwrap();
    fields(&graph)
}

/// The names of a graph's outputs, in order.
fn output_names(model: &[u8]) -> Vec<String> {
    graph(model)
        .into_iter()
        .filter(|(n, _)| *n == 12)
        .map(|(_, info)| {
            let (_, name) = fields(&info).into_iter().find(|(n, _)| *n == 1).unwrap();
            String::from_utf8(name).unwrap()
        })
        .collect()
}

/// **The edit appends two nodes and two outputs, drops the named output only, and leaves every other field of the model alone.**
/// **Mutation caught:** the original output kept; the other output dropped; the weights or the opset touched; a node lost.
#[test]
fn the_edit_replaces_the_named_output_and_keeps_the_rest() {
    let original = model();
    let patched = with_device_pick(&original, "fetch_name_0").expect("patched");
    assert_eq!(output_names(&original), ["keep", "fetch_name_0"]);
    assert_eq!(
        output_names(&patched),
        ["keep", "ctc_pick_ids", "ctc_pick_values"]
    );
    // everything but the outputs and the two new nodes is the original's, field for field
    let (before, after) = (graph(&original), graph(&patched));
    let kept = |fields: &[(u64, Vec<u8>)]| -> Vec<(u64, Vec<u8>)> {
        fields
            .iter()
            .filter(|(n, _)| !matches!(n, 12))
            .cloned()
            .collect()
    };
    assert_eq!(kept(&after)[..kept(&before).len()], kept(&before)[..]);
    let appended: Vec<_> = kept(&after)[kept(&before).len()..].to_vec();
    assert_eq!(appended.len(), 2);
    let op = |node: &[u8]| {
        let (_, op) = fields(node).into_iter().find(|(n, _)| *n == 4).unwrap();
        String::from_utf8(op).unwrap()
    };
    assert_eq!(
        [op(&appended[0].1), op(&appended[1].1)],
        ["ArgMax", "ReduceMax"]
    );
    assert_eq!(fields(&original).len(), fields(&patched).len());
    // a second edit finds the pick outputs already there; an unknown output and a non-model refuse
    assert!(with_device_pick(&patched, "ctc_pick_ids").is_err());
    assert!(with_device_pick(&original, "nothing").is_err());
    assert!(with_device_pick(b"not a model", "fetch_name_0").is_err());
    // the edit is a function of the bytes
    assert_eq!(
        with_device_pick(&original, "fetch_name_0").unwrap(),
        patched
    );
}

/// **The pinned recognition file with its pick has the listed structure.** The file is read from the model cache
/// (`tenta_test_models::cached("ppocr-v5-recognition/ppocrv5_rec.onnx")`, the model cache entry `ppocr-v5-recognition`, of the class
/// `PPOCR_REC_CLASS`). A machine
/// without it **fails** here, loudly; the one way to skip is to say so, with `TENTA_SKIP_PINNED_MODEL_TESTS=1`, so that a run cannot pass by skipping
/// unseen. The always-on guard of the edit's bytes is `a_hand_built_model_with_its_pick_has_the_pinned_digest`.
/// **Mutation caught:** any change of the appended nodes, attributes or outputs moves the structure digest.
#[test]
fn the_pinned_recognizer_with_its_pick_has_the_listed_structure() {
    let skip = std::env::var("TENTA_SKIP_PINNED_MODEL_TESTS").is_ok_and(|value| value == "1");
    let path = tenta_test_models::cached("ppocr-v5-recognition/ppocrv5_rec.onnx");
    let Ok(file) = std::fs::read(path) else {
        assert!(
            skip,
            "the pinned recognition file is not at {path:?}; fetch it into the model cache (`tenta models list`) or set TENTA_SKIP_PINNED_MODEL_TESTS=1"
        );
        eprintln!("skipped by TENTA_SKIP_PINNED_MODEL_TESTS: the pinned file is not here");
        return;
    };
    let structure = GraphStructure::read(&file).expect("the structure");
    if recognise(&structure, GRAPH_CLASSES) != Ok(PPOCR_REC_CLASS) {
        assert!(
            skip,
            "{path:?} is not of the recognition class; fetch it again or set TENTA_SKIP_PINNED_MODEL_TESTS=1"
        );
        eprintln!(
            "skipped by TENTA_SKIP_PINNED_MODEL_TESTS: the file is not of the recognition class"
        );
        return;
    }
    let patched = with_device_pick(&file, "fetch_name_0").expect("the pinned file takes the pick");
    let digest = GraphStructure::read(&patched)
        .expect("the picked structure")
        .digest();
    assert_eq!(
        digest.map(|b| format!("{b:02x}")).concat(),
        PPOCR_REC_PICK_STRUCTURE
            .map(|b| format!("{b:02x}"))
            .concat()
    );
}

/// **The pick is appended only in the operator sets it is valid in: 11 to 13 of the default domain.** ArgMax takes a negative axis from opset 11,
/// ReduceMax its axes as an attribute up to 13 (from 18 as an input, which the appended node does not state), and the registry resolves both
/// operators at those opsets; a model outside them, with none stated, or with only another domain's, is refused by the name `PickGraphOpset`.
/// A second domain beside the default one does not matter, and `ai.onnx` names the default domain.
///
/// **Mutation.** Drop the opset check (the edit reads no opset): the opsets 10, 14, 17, 18 and 21 models are patched, and so are those with none
/// or another domain's.
#[test]
fn the_pick_is_appended_only_in_the_operator_sets_it_is_valid_in() {
    for opset in [11, 12, 13] {
        assert!(
            with_device_pick(&model_with(&[(b"", opset)]), "fetch_name_0").is_ok(),
            "opset {opset}"
        );
    }
    for opset in [1, 9, 10, 14, 17, 18, 21] {
        let refused = with_device_pick(&model_with(&[(b"", opset)]), "fetch_name_0")
            .expect_err("outside the pick's operator sets");
        assert_eq!(refused.rule(), "PickGraphOpset", "opset {opset}");
    }
    let refused = |imports: &[(&[u8], u64)]| {
        with_device_pick(&model_with(imports), "fetch_name_0")
            .expect_err("refused")
            .rule()
    };
    assert_eq!(refused(&[]), "PickGraphOpset", "no import");
    assert_eq!(
        refused(&[(b"ai.onnx.ml", 2)]),
        "PickGraphOpset",
        "another domain only"
    );
    assert!(with_device_pick(&model_with(&[(b"ai.onnx", 13)]), "fetch_name_0").is_ok());
    // a lone import of another domain, in range or not, is no default import; two default imports are two answers
    assert_eq!(
        refused(&[(b"ai.onnx.ml", 12)]),
        "PickGraphOpset",
        "another domain only, in range"
    );
    assert_eq!(
        refused(&[(b"", 11), (b"ai.onnx", 13)]),
        "PickGraphOpset",
        "two default imports"
    );
    // a version that does not fit 64 bits is no version
    let mut wide = model();
    let import = ld(
        8,
        &[
            ld(1, b""),
            vec![
                0x10, 0x8b, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02,
            ],
        ]
        .concat(),
    );
    wide.splice(
        2..2 + ld(8, &[ld(1, b""), vi(2, 11)].concat()).len(),
        import,
    );
    assert_eq!(
        with_device_pick(&wide, "fetch_name_0")
            .expect_err("overflowing version")
            .rule(),
        "PickGraphOpset"
    );
    assert!(
        with_device_pick(
            &model_with(&[(b"com.example", 99), (b"", 12)]),
            "fetch_name_0"
        )
        .is_ok()
    );
    // a model that is not a model keeps its own refusal
    assert_eq!(
        with_device_pick(b"not a model", "fetch_name_0")
            .expect_err("x")
            .rule(),
        "PickGraph"
    );
}

/// **A hand-built model with its pick has the digest pinned here, with no model file**: the bytes of the edit (the nodes, their attributes, the outputs'
/// element types and shapes, the field order) cannot move unseen where the pinned recognizer's file is not at hand.
///
/// **Mutation.** Change any appended byte (the axis, the axes, an output's element type or a node's name): the digest moves.
#[test]
fn a_hand_built_model_with_its_pick_has_the_pinned_digest() {
    let patched = with_device_pick(&model(), "fetch_name_0").expect("patched");
    let digest: [u8; 32] = Sha256::digest(&patched).into();
    assert_eq!(
        digest.map(|b| format!("{b:02x}")).concat(),
        "8d2d74f7ca707a4a9a3bb7541b0fe48f9656da07a44d0cead4a67e0a74764abd"
    );
}
