// =============================================================================
// File: structure.rs
// Description: An ONNX graph's structure digest and class (ADR-0070 extended to `onnx-graph`): every pinned export recognised as
//              its class, the digest blind to weights, names, node order and encoding, and a mutant of the computation refused
//              at its first differing line.
// Example: cargo test -p tenta-tensor-processors --test structure
// =============================================================================

use std::collections::{BTreeMap, BTreeSet};
use tenta_tensor_processors::byte_graph::with_byte_input;
use tenta_tensor_processors::cut_graph::with_cut;
use tenta_tensor_processors::graph_classes::GRAPH_CLASSES;
use tenta_tensor_processors::pick_graph::with_device_pick;
use tenta_tensor_processors::structure::{
    ClassRule, GraphClass, GraphStructure, StructureRefusal, recognise,
};
use tenta_tensor_processors::{
    Dictionary, Form, PPOCR_REC_CLASS, PPOCR_REC_CLASS_COUNT, PPOCR_REC_PICK_STRUCTURE, Profile,
    RecognizerProfile, TensorProcessorRefusal, served_by,
};

/// The exports the vision roads pin, under the one test-models directory, with their class's family.
const EXPORTS: &[(&str, &str)] = &[
    ("onnx/yunet/face_detection_yunet_2023mar.onnx", "yunet"),
    ("onnx/ppocrv5/ppocrv5_det.onnx", "ppocr-det"),
    ("onnx/ppocrv5/ppocrv5_rec.onnx", "ppocr-rec"),
    ("onnx/yolo11n-face/model.onnx", "yolo-face"),
    ("onnx/yolov8n-pose/model.onnx", "yolo-pose"),
    ("onnx/yolox-tiny/yolox_tiny.onnx", "yolox"),
    ("onnx/movenet-lightning/model.onnx", "movenet"),
    (
        "onnx/mediapipe-palm/palm_detection_mediapipe_2023feb.onnx",
        "palm",
    ),
    (
        "onnx/mediapipe-hand/handpose_estimation_mediapipe_2023feb.onnx",
        "hand",
    ),
    ("onnx/buffalo_s/det_500m.onnx", "scrfd"),
    ("onnx/hsemotion/enet_b0_8_best_afew.onnx", "hsemotion"),
    (
        "supertonic-3/onnx/duration_predictor.onnx",
        "supertonic-duration",
    ),
    (
        "supertonic-3/onnx/text_encoder.onnx",
        "supertonic-text-encoder",
    ),
    (
        "supertonic-3/onnx/vector_estimator.onnx",
        "supertonic-vector-estimator",
    ),
    ("supertonic-3/onnx/vocoder.onnx", "supertonic-vocoder"),
];

/// The classes of [`EXPORTS`] the host loads as they were exported (Supertonic-3's four graphs): no profile, no form.
const SERVED_AS_EXPORTED: &[&str] = &[
    "supertonic-duration",
    "supertonic-text-encoder",
    "supertonic-vector-estimator",
    "supertonic-vocoder",
];

/// The export a test rewrites: YOLO11n face (a Concat, strided Convs, Reshapes on initializer shapes, Sigmoids).
const REWRITTEN: &str = "onnx/yolo11n-face/model.onnx";

fn export(name: &str) -> Option<Vec<u8>> {
    let bytes = std::fs::read(tenta_test_models::path(name)).ok();
    if bytes.is_none() {
        eprintln!("skipped: {name} is not under the test models");
    }
    bytes
}

fn class(family: &'static str) -> GraphClass {
    GraphClass {
        family,
        revision: 1,
    }
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    GraphStructure::read(bytes).expect("the structure").digest()
}

/// The detector profiles, each with its class.
const PROFILES: &[&Profile] = &[
    &tenta_tensor_processors::YUNET,
    &tenta_tensor_processors::SCRFD,
    &tenta_tensor_processors::PPOCR_DET,
    &tenta_tensor_processors::YOLO_FACE,
    &tenta_tensor_processors::YOLO_POSE,
    &tenta_tensor_processors::YOLOX,
    &tenta_tensor_processors::HSEMOTION,
    &tenta_tensor_processors::MOVENET,
    &tenta_tensor_processors::MEDIAPIPE_PALM,
    &tenta_tensor_processors::MEDIAPIPE_HAND,
];

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// **Every form the host makes of an export is the one its profile lists, and is served by that profile**: an export cut by its
/// profile's cut reads to [`Profile::cut_structure`], the loaded file with the byte input to [`Profile::byte_structure`], and the
/// recognition export with the device pick to [`PPOCR_REC_PICK_STRUCTURE`]; [`served_by`] answers the export, the cut and the
/// byte file each with its profile and form. The export re-trained (its trained weights noise) makes the same forms. A form a profile does not list yet is named with its digest, and the test fails.
///
/// **Mutation.** Change an edit (the cut's ports, the byte input's normalisation, the pick's ports), list one profile's form under
/// another, or answer a form for a digest no profile lists: a form reads to another digest, or is served by no profile or the
/// wrong one.
#[test]
fn every_form_the_host_makes_is_its_profiles() {
    let mut unlisted = Vec::new();
    for (name, family) in EXPORTS {
        let Some(read) = export(name) else {
            continue;
        };
        // the export, and the export re-trained (every trained weight's values others): one form a profile lists for both
        let retrained = pb::with_graph(&read, pb::noise);
        for bytes in [read, retrained] {
            forms_of(name, family, &bytes, &mut unlisted);
        }
    }
    unlisted.dedup();
    assert!(unlisted.is_empty(), "forms not listed: {unlisted:#?}");
}

/// The forms [`every_form_the_host_makes_is_its_profiles`] makes of the export `bytes` of `family`, each not listed pushed to
/// `unlisted`.
fn forms_of(name: &str, family: &str, bytes: &[u8], unlisted: &mut Vec<String>) {
    let bytes = bytes.to_vec();
    if family == PPOCR_REC_CLASS.family {
        let picked = with_device_pick(&bytes, "fetch_name_0").expect("the pick");
        let found = digest(&picked);
        if found != PPOCR_REC_PICK_STRUCTURE {
            unlisted.push(format!("{family} pick {}", hex(&found)));
        }
        return;
    }
    if SERVED_AS_EXPORTED.contains(&family) {
        // a speech graph is loaded as it was exported: the host makes no form of it, and no detector profile claims it
        let structure = GraphStructure::read(&bytes).expect("the structure");
        assert_eq!(served_by(&structure, PROFILES), None, "{name}");
        return;
    }
    let profile = PROFILES
        .iter()
        .copied()
        .find(|profile| profile.class.family == family && profile.class.revision == 1)
        .unwrap_or_else(|| panic!("no profile serves {family}"));
    let served = |bytes: &[u8]| {
        served_by(
            &GraphStructure::read(bytes).expect("the structure"),
            PROFILES,
        )
        .map(|served| (served.profile.name, served.form))
    };
    assert_eq!(served(&bytes), Some((profile.name, Form::Export)), "{name}");
    let loaded = match profile.cut {
        Some(cut) => {
            let file = with_cut(&bytes, cut).expect("the cut");
            let found = digest(&file);
            if Some(found) == profile.cut_structure {
                assert_eq!(served(&file), Some((profile.name, Form::Cut)), "{name} cut");
            } else {
                unlisted.push(format!("{family} cut {}", hex(&found)));
            }
            file
        }
        None => {
            assert_eq!(profile.cut_structure, None, "{family}");
            bytes
        }
    };
    let with_bytes = with_byte_input(&loaded, &profile.normalise).expect("the byte input");
    let found = digest(&with_bytes);
    if Some(found) == profile.byte_structure {
        assert_eq!(
            served(&with_bytes),
            Some((profile.name, Form::Bytes)),
            "{name} bytes"
        );
    } else {
        unlisted.push(format!("{family} bytes {}", hex(&found)));
    }
}

/// **A read holds at most its bound**: within a bound past its text an export reads to the digest an unbounded read gives;
/// within a bound below it, the read is refused by name (`Bound`) before it holds the text.
///
/// **Mutation.** Charge nothing for a value list, a name or a line, or charge after the list is read: the small bound reads the
/// export, or the refusal is another.
#[test]
fn a_read_holds_at_most_its_bound() {
    let Some(bytes) = export(REWRITTEN) else {
        return;
    };
    let whole = GraphStructure::read(&bytes).expect("the structure");
    let text: usize = whole.lines.iter().map(String::len).sum();
    let bounded = GraphStructure::read_within(&bytes, 64 * text as u64).expect("within the bound");
    assert_eq!(bounded.digest(), whole.digest());
    assert_eq!(
        GraphStructure::read_within(&bytes, text as u64 / 2).err(),
        Some(StructureRefusal::Bound)
    );
}

/// **Every pinned export is its class, and its listing is the asset's**: each export a machine holds reads to the class its row
/// names, and the listing the `structure-listing` example writes for it is the one its rule lists, byte for byte.
///
/// **Mutation.** Drop a line from a listing, list one export under another family, or change the canonical text (any rule of
/// it): an export reads to another digest and is refused, or its listing differs. Each class's `convs` is its export's, and a
/// rule one Conv off refuses the export naming both counts (mutation: drop the Conv check from the rule).
#[test]
fn every_pinned_export_is_its_class() {
    for (name, family) in EXPORTS {
        let Some(bytes) = export(name) else {
            continue;
        };
        let structure = GraphStructure::read(&bytes).expect("the structure");
        assert_eq!(
            recognise(&structure, GRAPH_CLASSES),
            Ok(class(family)),
            "{name}"
        );
        let rule = GRAPH_CLASSES
            .iter()
            .find(|rule| rule.class == class(family))
            .expect("a rule");
        assert!(
            rule.exports.contains(&structure.export_listing().as_str()),
            "{name}: the listing is the asset's"
        );
        // the class's Conv count is the export's, and a rule that says otherwise refuses it at that check, by its count
        assert_eq!(structure.convs(), rule.convs, "{name}");
        let miscounted = ClassRule {
            convs: rule.convs + 1,
            ..rule.clone()
        };
        let refused = recognise(&structure, std::slice::from_ref(&miscounted)).expect_err(name);
        assert_eq!(
            refused.difference,
            format!(
                "{} Conv nodes where the class has {}",
                rule.convs,
                rule.convs + 1
            ),
            "{name}"
        );
    }
}

/// **The classes are distinct**: one rule a family's revision, every listing parses, and no two listed exports share a digest.
///
/// **Mutation.** Copy one family's listing under another: two digests agree.
#[test]
fn the_classes_are_distinct() {
    let mut classes = BTreeSet::new();
    let mut digests = BTreeMap::new();
    for rule in GRAPH_CLASSES {
        assert!(classes.insert(rule.class), "{:?} is one rule", rule.class);
        assert!(!rule.exports.is_empty(), "{:?} lists an export", rule.class);
        for listing in rule.exports {
            let first = listing.lines().next().expect("a digest line");
            let hex = first.strip_prefix("digest ").expect("`digest <hex>`");
            assert_eq!(hex.len(), 64);
            assert!(
                listing
                    .lines()
                    .skip(1)
                    .all(|line| line.len() == 16 && u64::from_str_radix(line, 16).is_ok()),
                "{:?}: every line a fingerprint",
                rule.class
            );
            if let Some(other) = digests.insert(hex.to_owned(), rule.class) {
                panic!("{:?} and {other:?} list one digest", rule.class);
            }
        }
        for op in rule.required {
            assert!(
                rule.allowed.contains(op),
                "{:?}: `{op}` is allowed",
                rule.class
            );
        }
    }
}

/// **The digest is blind to the weights' values, the names, the order and the encoding**: every float weight filled with other
/// values (a value read at a value-bearing operand, a Resize's scales, is structure and kept), every value and node renamed, the
/// nodes and the initializers in reverse order and in three drawn orders, every float initializer's raw
/// bytes moved into `float_data` and every `int64` one's into `int64_data`: each export reads to its own digest and class.
///
/// **Mutation.** Write a float weight's values into the text, keep a name, write nodes in the file's order, or read typed fields
/// to other text than raw bytes: a rewritten export reads to another digest.
#[test]
fn the_digest_is_blind_to_weights_names_order_and_encoding() {
    for (name, family) in EXPORTS {
        let Some(bytes) = export(name) else {
            continue;
        };
        let want = digest(&bytes);
        for (what, rewritten) in [
            ("noise", pb::with_graph(&bytes, pb::noise)),
            ("names", pb::with_graph(&bytes, pb::rename)),
            ("order", pb::with_graph(&bytes, pb::reverse)),
            ("a shuffle", pb::with_graph(&bytes, |g| pb::shuffle(g, 1))),
            (
                "another shuffle",
                pb::with_graph(&bytes, |g| pb::shuffle(g, 2)),
            ),
            (
                "a third shuffle",
                pb::with_graph(&bytes, |g| pb::shuffle(g, 3)),
            ),
            ("typed fields", pb::with_graph(&bytes, pb::typed)),
            (
                "empty trailing results",
                pb::with_graph(&bytes, pb::trailing_empty),
            ),
            (
                "all four",
                pb::with_graph(&bytes, |g| pb::typed(pb::reverse(pb::rename(pb::noise(g))))),
            ),
        ] {
            assert_ne!(rewritten, bytes, "{name}: {what} rewrites the file");
            let structure = GraphStructure::read(&rewritten).expect("the structure");
            assert_eq!(structure.digest(), want, "{name}: {what}");
            assert_eq!(
                recognise(&structure, GRAPH_CLASSES),
                Ok(class(family)),
                "{name}: {what}"
            );
        }
    }
}

/// **A change of the computation is another digest, refused at its first differing line**: a Concat's axis, a Conv's strides,
/// a node dropped, a weight's dimensions, a Reshape's shape and a Split's sizes each give YOLO11n face another digest, and the refusal names its
/// class as the nearest and the first line that is not the listed export's.
///
/// **Mutation.** Leave the attributes, the dimensions or an integer initializer's values out of the text: a mutant keeps the
/// digest and is recognised.
#[test]
fn a_mutant_is_refused_at_its_first_differing_line() {
    let Some(bytes) = export(REWRITTEN) else {
        return;
    };
    let want = digest(&bytes);
    let mutants = [
        ("a Concat's axis", pb::with_graph(&bytes, pb::concat_axis)),
        ("a Conv's strides", pb::with_graph(&bytes, pb::conv_strides)),
        ("a dropped node", pb::with_graph(&bytes, pb::drop_sigmoid)),
        ("a weight's dims", pb::with_graph(&bytes, pb::weight_dims)),
        (
            "a Reshape's shape",
            pb::with_graph(&bytes, pb::reshape_shape),
        ),
        ("a Split's sizes", pb::with_graph(&bytes, pb::split_sizes)),
    ];
    for (what, mutant) in mutants {
        let structure = GraphStructure::read(&mutant).expect("the structure");
        assert_ne!(structure.digest(), want, "{what} changes the digest");
        let refusal = recognise(&structure, GRAPH_CLASSES).expect_err("refused");
        assert_eq!(refusal.nearest, Some(class("yolo-face")), "{what}");
        assert!(
            refusal.difference.starts_with("line "),
            "{what}: {}",
            refusal.difference
        );
        eprintln!("{what}: {refusal}");
    }
}

/// A protobuf codec for rewriting a model in a test: a field's number, wire type and value (a varint's value, or the payload).
mod pb {
    #[derive(Clone, Debug)]
    pub struct F {
        pub n: u64,
        pub w: u64,
        pub int: u64,
        pub bytes: Vec<u8>,
    }

    fn read_varint(b: &[u8], at: &mut usize) -> u64 {
        let mut value = 0_u64;
        let mut shift = 0;
        loop {
            let byte = b[*at];
            *at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return value;
            }
            shift += 7;
        }
    }

    fn varint(mut value: u64, out: &mut Vec<u8>) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    pub fn parse(b: &[u8]) -> Vec<F> {
        let mut at = 0;
        let mut out = Vec::new();
        while at < b.len() {
            let key = read_varint(b, &mut at);
            let (n, w) = (key >> 3, key & 7);
            let mut f = F {
                n,
                w,
                int: 0,
                bytes: Vec::new(),
            };
            match w {
                0 => f.int = read_varint(b, &mut at),
                1 => {
                    f.bytes = b[at..at + 8].to_vec();
                    at += 8;
                }
                2 => {
                    let length = read_varint(b, &mut at) as usize;
                    f.bytes = b[at..at + length].to_vec();
                    at += length;
                }
                5 => {
                    f.bytes = b[at..at + 4].to_vec();
                    at += 4;
                }
                _ => panic!("wire type {w}"),
            }
            out.push(f);
        }
        out
    }

    pub fn encode(fields: &[F]) -> Vec<u8> {
        let mut out = Vec::new();
        for f in fields {
            varint(f.n << 3 | f.w, &mut out);
            match f.w {
                0 => varint(f.int, &mut out),
                2 => {
                    varint(f.bytes.len() as u64, &mut out);
                    out.extend_from_slice(&f.bytes);
                }
                _ => out.extend_from_slice(&f.bytes),
            }
        }
        out
    }

    fn bytes(n: u64, payload: Vec<u8>) -> F {
        F {
            n,
            w: 2,
            int: 0,
            bytes: payload,
        }
    }

    fn text(f: &F) -> String {
        String::from_utf8(f.bytes.clone()).expect("UTF-8")
    }

    /// The model with its graph's fields rewritten by `rewrite`.
    pub fn with_graph(model: &[u8], rewrite: impl FnOnce(Vec<F>) -> Vec<F>) -> Vec<u8> {
        let mut fields = parse(model);
        let graph = fields.iter_mut().find(|f| f.n == 7).expect("a graph");
        graph.bytes = encode(&rewrite(parse(&graph.bytes)));
        encode(&fields)
    }

    /// Rewrites every sub-message of `fields` numbered `n` with `rewrite`.
    fn each(fields: &mut [F], n: u64, mut rewrite: impl FnMut(Vec<F>) -> Vec<F>) {
        for f in fields.iter_mut().filter(|f| f.n == n && f.w == 2) {
            f.bytes = encode(&rewrite(parse(&f.bytes)));
        }
    }

    fn data_type(tensor: &[F]) -> u64 {
        tensor.iter().find(|f| f.n == 2).map_or(0, |f| f.int)
    }

    /// The names read at a value-bearing operand (a Resize's scales, a Pad's constant): structure, so a re-training keeps them.
    fn value_bearing(graph: &[F]) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        for node in graph.iter().filter(|f| f.n == 1).map(|f| parse(&f.bytes)) {
            let op = op_of(&node);
            for (slot, operand) in node.iter().filter(|f| f.n == 1).enumerate() {
                let bearing = match op.as_str() {
                    "Reshape" | "Expand" | "Tile" => slot == 1,
                    "Slice" => (1..=4).contains(&slot),
                    "Resize" | "Pad" => (1..=3).contains(&slot),
                    "ConstantOfShape" => slot == 0,
                    _ => false,
                };
                if bearing {
                    out.insert(text(operand));
                }
            }
        }
        out
    }

    /// The names an operator whose weights are trained reads (a single-element one is a parameter there).
    fn read_by_trained(graph: &[F]) -> std::collections::BTreeSet<String> {
        const TRAINED: &[&str] = &[
            "BatchNormalization",
            "Conv",
            "ConvTranspose",
            "Gemm",
            "InstanceNormalization",
            "LayerNormalization",
            "MatMul",
            "PRelu",
        ];
        graph
            .iter()
            .filter(|f| f.n == 1)
            .map(|f| parse(&f.bytes))
            .filter(|node| TRAINED.contains(&op_of(node).as_str()))
            .flat_map(|node| node.into_iter().filter(|f| f.n == 1).map(|f| text(&f)))
            .collect()
    }

    /// Every trained weight's values replaced by others (raw bytes or `float_data`): a value read at a value-bearing operand and
    /// a single-element constant (no trained operator reads it) are structure, and kept.
    pub fn noise(mut graph: Vec<F>) -> Vec<F> {
        let kept = value_bearing(&graph);
        let trained = read_by_trained(&graph);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        each(&mut graph, 5, |mut tensor| {
            let named = tensor
                .iter()
                .find(|f| f.n == 8)
                .map(text)
                .unwrap_or_default();
            let single = dims(&tensor).iter().product::<u64>() == 1;
            if data_type(&tensor) == 1
                && !kept.contains(&named)
                && (!single || trained.contains(&named))
            {
                for f in tensor.iter_mut().filter(|f| f.n == 9 || f.n == 4) {
                    for chunk in f.bytes.as_chunks_mut::<4>().0 {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let value = (state >> 40) as f32 / (1 << 24) as f32 - 0.5;
                        chunk.copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
            tensor
        });
        graph
    }

    /// Every value, node and initializer renamed, consistently.
    pub fn rename(mut graph: Vec<F>) -> Vec<F> {
        let mut names = std::collections::BTreeMap::new();
        let mut name = |old: &F| -> Vec<u8> {
            let old = text(old);
            if old.is_empty() {
                return Vec::new();
            }
            let next = names.len();
            names
                .entry(old)
                .or_insert_with(|| format!("renamed_{}", 1_000_000 - next))
                .clone()
                .into_bytes()
        };
        for f in graph
            .iter_mut()
            .filter(|f| f.w == 2 && matches!(f.n, 1 | 5 | 11..=13))
        {
            let mut inner = parse(&f.bytes);
            match f.n {
                // a node: its operands, results and own name
                1 => {
                    for g in inner.iter_mut().filter(|g| matches!(g.n, 1 | 2)) {
                        g.bytes = name(g);
                    }
                    for g in inner.iter_mut().filter(|g| g.n == 3) {
                        g.bytes = b"a node".to_vec();
                    }
                }
                // an initializer
                5 => {
                    for g in inner.iter_mut().filter(|g| g.n == 8) {
                        g.bytes = name(g);
                    }
                }
                // a port or a value's type
                11..=13 => {
                    for g in inner.iter_mut().filter(|g| g.n == 1) {
                        g.bytes = name(g);
                    }
                }
                _ => continue,
            }
            f.bytes = encode(&inner);
        }
        graph
    }

    /// The nodes and the initializers in reverse order (the other fields where they were).
    pub fn reverse(graph: Vec<F>) -> Vec<F> {
        let nodes: Vec<F> = graph.iter().filter(|f| f.n == 1).rev().cloned().collect();
        let initializers: Vec<F> = graph.iter().filter(|f| f.n == 5).rev().cloned().collect();
        let mut out: Vec<F> = graph.into_iter().filter(|f| f.n != 1 && f.n != 5).collect();
        out.extend(initializers);
        out.extend(nodes);
        out
    }

    /// The nodes and the initializers in an order a seed draws (Fisher-Yates), the other fields where they were.
    pub fn shuffle(graph: Vec<F>, seed: u64) -> Vec<F> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut draw = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        let mut nodes: Vec<F> = graph.iter().filter(|f| f.n == 1).cloned().collect();
        let mut initializers: Vec<F> = graph.iter().filter(|f| f.n == 5).cloned().collect();
        for list in [&mut nodes, &mut initializers] {
            for k in (1..list.len()).rev() {
                list.swap(k, draw(k + 1));
            }
        }
        let mut out: Vec<F> = graph.into_iter().filter(|f| f.n != 1 && f.n != 5).collect();
        out.extend(initializers);
        out.extend(nodes);
        out
    }

    /// Every float initializer's raw bytes moved into packed `float_data`, every `int64` one's into packed `int64_data`.
    pub fn typed(mut graph: Vec<F>) -> Vec<F> {
        each(&mut graph, 5, |tensor| {
            let element = data_type(&tensor);
            tensor
                .into_iter()
                .map(|f| match (f.n, element) {
                    (9, 1) => bytes(4, f.bytes),
                    (9, 7) => {
                        let mut packed = Vec::new();
                        for chunk in f.bytes.as_chunks::<8>().0 {
                            varint(u64::from_le_bytes(*chunk), &mut packed);
                        }
                        bytes(7, packed)
                    }
                    _ => f,
                })
                .collect()
        });
        graph
    }

    fn op_of(node: &[F]) -> String {
        node.iter().find(|f| f.n == 4).map(text).unwrap_or_default()
    }

    /// The first node of operator `op` rewritten by `rewrite`.
    fn first_node(mut graph: Vec<F>, op: &str, rewrite: impl FnOnce(Vec<F>) -> Vec<F>) -> Vec<F> {
        let node = graph
            .iter_mut()
            .find(|f| f.n == 1 && op_of(&parse(&f.bytes)) == op)
            .expect("a node of the operator");
        node.bytes = encode(&rewrite(parse(&node.bytes)));
        graph
    }

    /// The attribute `name` of a node rewritten by `rewrite`.
    fn attribute(mut node: Vec<F>, name: &str, rewrite: impl FnOnce(Vec<F>) -> Vec<F>) -> Vec<F> {
        let attribute = node
            .iter_mut()
            .find(|f| f.n == 5 && parse(&f.bytes).iter().any(|g| g.n == 1 && text(g) == name))
            .expect("the attribute");
        attribute.bytes = encode(&rewrite(parse(&attribute.bytes)));
        node
    }

    pub fn concat_axis(graph: Vec<F>) -> Vec<F> {
        first_node(graph, "Concat", |node| {
            attribute(node, "axis", |mut a| {
                let i = a.iter_mut().find(|g| g.n == 3).expect("an integer");
                i.int = if i.int == 1 { 2 } else { 1 };
                a
            })
        })
    }

    pub fn conv_strides(graph: Vec<F>) -> Vec<F> {
        first_node(graph, "Conv", |node| {
            attribute(node, "strides", |a| {
                let mut packed = Vec::new();
                varint(3, &mut packed);
                varint(3, &mut packed);
                let mut a: Vec<F> = a.into_iter().filter(|g| g.n != 8).collect();
                a.push(bytes(8, packed));
                a
            })
        })
    }

    /// The first Sigmoid dropped, its readers reading its operand.
    pub fn drop_sigmoid(graph: Vec<F>) -> Vec<F> {
        let at = graph
            .iter()
            .position(|f| f.n == 1 && op_of(&parse(&f.bytes)) == "Sigmoid")
            .expect("a Sigmoid");
        let node = parse(&graph[at].bytes);
        let operand = node
            .iter()
            .find(|f| f.n == 1)
            .expect("an operand")
            .bytes
            .clone();
        let result = node
            .iter()
            .find(|f| f.n == 2)
            .expect("a result")
            .bytes
            .clone();
        let mut out = Vec::new();
        for (k, mut f) in graph.into_iter().enumerate() {
            if k == at {
                continue;
            }
            if f.n == 1 {
                let mut inner = parse(&f.bytes);
                for g in inner.iter_mut().filter(|g| g.n == 1 && g.bytes == result) {
                    g.bytes.clone_from(&operand);
                }
                f.bytes = encode(&inner);
            }
            out.push(f);
        }
        out
    }

    fn dims(tensor: &[F]) -> Vec<u64> {
        let mut out = Vec::new();
        for f in tensor.iter().filter(|f| f.n == 1) {
            if f.w == 0 {
                out.push(f.int);
            } else {
                let mut at = 0;
                while at < f.bytes.len() {
                    out.push(read_varint(&f.bytes, &mut at));
                }
            }
        }
        out
    }

    /// The first four-dimensional float weight whose first two dimensions differ, those two swapped.
    pub fn weight_dims(mut graph: Vec<F>) -> Vec<F> {
        let weight = graph
            .iter_mut()
            .find(|f| {
                f.n == 5 && {
                    let tensor = parse(&f.bytes);
                    let d = dims(&tensor);
                    data_type(&tensor) == 1 && d.len() == 4 && d[0] != d[1]
                }
            })
            .expect("a four-dimensional weight");
        let tensor = parse(&weight.bytes);
        let mut d = dims(&tensor);
        d.swap(0, 1);
        let mut packed = Vec::new();
        for value in d {
            varint(value, &mut packed);
        }
        let mut tensor: Vec<F> = tensor.into_iter().filter(|f| f.n != 1).collect();
        tensor.insert(0, bytes(1, packed));
        weight.bytes = encode(&tensor);
        graph
    }

    /// The first Reshape's shape (an initializer, or a Constant's tensor) with its first value doubled.
    pub fn reshape_shape(graph: Vec<F>) -> Vec<F> {
        int64_operand(graph, "Reshape", |values| values[0] = values[0] * 2 + 1)
    }

    /// The first Split's sizes (a small integer initializer at an operand that is not shape-bearing) moved by one between its
    /// first two pieces.
    pub fn split_sizes(graph: Vec<F>) -> Vec<F> {
        int64_operand(graph, "Split", |values| {
            values[0] -= 1;
            values[1] += 1;
        })
    }

    /// Every node with an empty result appended (an optional result left out and one named empty are one node).
    pub fn trailing_empty(mut graph: Vec<F>) -> Vec<F> {
        each(&mut graph, 1, |mut node| {
            node.push(bytes(2, Vec::new()));
            node
        });
        graph
    }

    /// The first node of `op`'s second operand (an `int64` initializer or a Constant's tensor) rewritten by `change`.
    fn int64_operand(mut graph: Vec<F>, op: &str, change: impl Fn(&mut [i64])) -> Vec<F> {
        let shape = graph
            .iter()
            .filter(|f| f.n == 1)
            .map(|f| parse(&f.bytes))
            .find(|node| op_of(node) == op)
            .and_then(|node| node.iter().filter(|f| f.n == 1).nth(1).map(text))
            .expect("the operand");
        let double = |tensor: Vec<F>| -> Vec<F> {
            tensor
                .into_iter()
                .map(|mut f| {
                    if f.n == 9 {
                        let mut values: Vec<i64> = f
                            .bytes
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|c| i64::from_le_bytes(*c))
                            .collect();
                        change(&mut values);
                        f.bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    }
                    f
                })
                .collect()
        };
        for f in graph
            .iter_mut()
            .filter(|f| f.w == 2 && matches!(f.n, 1 | 5))
        {
            let inner = parse(&f.bytes);
            if f.n == 5 && inner.iter().any(|g| g.n == 8 && text(g) == shape) {
                f.bytes = encode(&double(inner));
                return graph;
            }
            if f.n == 1
                && op_of(&inner) == "Constant"
                && inner.iter().any(|g| g.n == 2 && text(g) == shape)
            {
                let rewritten = attribute(inner, "value", |a| {
                    a.into_iter()
                        .map(|mut g| {
                            if g.n == 5 {
                                g.bytes = encode(&double(parse(&g.bytes)));
                            }
                            g
                        })
                        .collect()
                });
                f.bytes = encode(&rewritten);
                return graph;
            }
        }
        panic!("the operand `{shape}` is neither an initializer nor a Constant");
    }
}

/// **A recognizer's dictionary is its class's length** (ADR-0070 extended to `onnx-graph`): the recognition export's head is a
/// MatMul by a weight of [`PPOCR_REC_CLASS_COUNT`] columns, which its structure digest fixes for every graph of the class; the
/// pinned dictionary's entries and the CTC blank are that many, and a dictionary one entry short or long is refused.
///
/// **Mutation.** Drop the length check of `RecognizerProfile::with_dictionary`: the short and long dictionaries are admitted.
#[test]
fn a_recognizer_dictionary_is_its_class_length() {
    assert_eq!(
        Dictionary::ppocrv5()
            .expect("the pinned dictionary")
            .entries()
            .len()
            + 1,
        PPOCR_REC_CLASS_COUNT
    );
    assert!(RecognizerProfile::ppocrv5().is_ok());
    let pinned = std::str::from_utf8(include_bytes!("../assets/ppocrv5_dict.txt")).expect("utf-8");
    let short = pinned.lines().skip(1).collect::<Vec<_>>().join("\n");
    let long = format!("{pinned}one more\n");
    for (what, text) in [("short", short), ("long", long)] {
        let dictionary = Dictionary::from_bytes(text.as_bytes()).expect(what);
        assert_eq!(
            RecognizerProfile::with_dictionary(dictionary).err(),
            Some(TensorProcessorRefusal::CtcClasses),
            "{what}"
        );
    }
    let Some(bytes) = export("onnx/ppocrv5/ppocrv5_rec.onnx") else {
        return;
    };
    let structure = GraphStructure::read(&bytes).expect("the structure");
    assert_eq!(recognise(&structure, GRAPH_CLASSES), Ok(PPOCR_REC_CLASS));
    let head = format!(",{PPOCR_REC_CLASS_COUNT}]");
    assert!(
        structure
            .lines
            .iter()
            .any(|line| line.starts_with("MatMul(") && line.contains(&head)),
        "the export's head scores {PPOCR_REC_CLASS_COUNT} classes"
    );
}
