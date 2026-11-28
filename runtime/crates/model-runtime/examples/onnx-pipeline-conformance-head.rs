// =============================================================================
// File: onnx-pipeline-conformance-head.rs
// Description: Writes the `onnx-graph` profile version 2 conformance head and its one weight (TF-P02-080): the ONNX model
//              `y = Slice(Concat(Mul(x, w), x; axis 1); starts 1, ends 5, axes 1)` over `x f32[2, 3]` with `w f32[1, 3]`
//              = (2, -1, 0.5), compiled by the production path. The device crate embeds the two files
//              (`crates/device/src/plugin/conformance/onnx-graph-conformance-pipeline.{head,w0}`).
// Example: cargo run -p tenta-model-runtime --example onnx-pipeline-conformance-head -- <out-dir>
// =============================================================================

use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};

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

fn value_info(name: &str, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, 1), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

fn node(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
    let mut body: Vec<u8> = inputs.iter().flat_map(|i| ld(1, i.as_bytes())).collect();
    body.extend(outputs.iter().flat_map(|o| ld(2, o.as_bytes())));
    body.extend(ld(3, b"n"));
    body.extend(ld(4, op.as_bytes()));
    body.extend(attributes.iter().flat_map(|a| ld(5, a)));
    body
}

fn tensor(name: &str, dtype: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
    body.extend(vi(2, dtype));
    body.extend(ld(8, name.as_bytes()));
    body.extend(ld(9, raw));
    body
}

fn int64s(name: &str, values: &[i64]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(name, 7, &[values.len() as u64], &raw)
}

fn main() {
    let out = std::env::args().nth(1).expect("an output directory");
    let weight: Vec<u8> = [2.0_f32, -1.0, 0.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let axis = [ld(1, b"axis"), vi(3, 1), vi(20, 2)].concat();
    let nodes = [
        node("Mul", &["x", "w"], &["m"], &[]),
        node("Concat", &["m", "x"], &["c"], &[axis]),
        node("Slice", &["c", "s", "e", "a"], &["y"], &[]),
    ];
    let initializers = [
        tensor("w", 1, &[1, 3], &weight),
        int64s("s", &[1]),
        int64s("e", &[5]),
        int64s("a", &[1]),
    ];
    let mut graph: Vec<u8> = nodes.iter().flat_map(|n| ld(1, n)).collect();
    graph.extend(ld(2, b"g"));
    graph.extend(initializers.iter().flat_map(|t| ld(5, t)));
    graph.extend(ld(11, &value_info("x", &[2, 3])));
    graph.extend(ld(12, &value_info("y", &[2, 4])));
    let model = [
        vi(1, 6),
        ld(8, &[ld(1, b""), vi(2, 11)].concat()),
        ld(7, &graph),
    ]
    .concat();
    let mut construction = prepare_onnx_graph(&model, Vec::new(), &OnnxGraphAllowance::DEFAULT)
        .expect("the document is read");
    build_onnx_graph(&mut construction).expect("the head is built");
    let artifact = construction.result().expect("the artifact");
    assert_eq!(artifact.profile().version, 2);
    // the weights the head binds are the initializers it references, in first-reference order: w, then the three Slice lists
    // are folded into the record, so the one weight is `w`
    assert_eq!(artifact.weights().len(), 1, "one weight");
    std::fs::write(
        std::path::Path::new(&out).join("onnx-graph-conformance-pipeline.head"),
        artifact.head(),
    )
    .expect("head");
    std::fs::write(
        std::path::Path::new(&out).join("onnx-graph-conformance-pipeline.w0"),
        &artifact.weights()[0],
    )
    .expect("weight");
    println!(
        "head {} bytes, weight {} bytes, profile version {}",
        artifact.head().len(),
        artifact.weights()[0].len(),
        artifact.profile().version
    );
}
