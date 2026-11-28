// =============================================================================
// File: onnx_writer.rs
// Description: A minimal ONNX writer for the S4d construction controls, field for field the S2
//              corpus generator's (`evidence/TF-P02-080/s2-yunet-b3-readiness-20261005/corpus/`).
// Example: let bytes = onnx_writer::add(1 << 20, false);
// =============================================================================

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

const FLOAT: u64 = 1;

fn value_info(name: &str, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, FLOAT), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

fn node(op: &str, inputs: &[&str], outputs: &[&str], name: &str) -> Vec<u8> {
    let mut body: Vec<u8> = inputs.iter().flat_map(|i| ld(1, i.as_bytes())).collect();
    body.extend(outputs.iter().flat_map(|o| ld(2, o.as_bytes())));
    [body, ld(3, name.as_bytes()), ld(4, op.as_bytes())].concat()
}

fn model(nodes: &[Vec<u8>], initializers: &[Vec<u8>], input: &[u8], output: &[u8]) -> Vec<u8> {
    let mut graph: Vec<u8> = nodes.iter().flat_map(|n| ld(1, n)).collect();
    graph.extend(ld(2, b"g"));
    graph.extend(initializers.iter().flat_map(|t| ld(5, t)));
    graph.extend(ld(11, input));
    graph.extend(ld(12, output));
    [
        vi(1, 6),
        ld(8, &[ld(1, b""), vi(2, 11)].concat()),
        ld(7, &graph),
    ]
    .concat()
}

/// The weight `add` writes: element `i` is `i mod 251` as `f32`.
pub(crate) fn weight(n: u64) -> Vec<u8> {
    (0..n)
        .flat_map(|i| ((i % 251) as f32).to_le_bytes())
        .collect()
}

/// `y = x + w` over `[1, n]`; the weight is `raw_data`, or packed `float_data` when `typed`.
pub(crate) fn add(n: u64, typed: bool) -> Vec<u8> {
    let mut tensor: Vec<u8> = [vi(1, 1), vi(1, n), vi(2, FLOAT), ld(8, b"w")].concat();
    tensor.extend(ld(if typed { 4 } else { 9 }, &weight(n)));
    model(
        &[node("Add", &["x", "w"], &["y"], "n0")],
        &[tensor],
        &value_info("x", &[1, n]),
        &value_info("y", &[1, n]),
    )
}

/// A chain of `count` `Relu` nodes over `[1, 4]`: structure without weights, about four wire
/// fields and twenty document bytes per node.
pub(crate) fn relu_chain(count: usize) -> Vec<u8> {
    let nodes: Vec<Vec<u8>> = (0..count)
        .map(|i| {
            let input = if i == 0 {
                "x".to_owned()
            } else {
                format!("t{}", i - 1)
            };
            let output = if i + 1 == count {
                "y".to_owned()
            } else {
                format!("t{i}")
            };
            node("Relu", &[&input], &[&output], &format!("n{i}"))
        })
        .collect();
    model(
        &nodes,
        &[],
        &value_info("x", &[1, 4]),
        &value_info("y", &[1, 4]),
    )
}

/// `y = Reshape(x[1, 4, 8, 8], s)` whose shape `s` holds `n` ones as packed `int64_data`, one
/// byte per value.
pub(crate) fn reshape_typed(n: u64) -> Vec<u8> {
    let ones = vec![1_u8; usize::try_from(n).expect("a count")];
    let tensor = [vi(1, n), vi(2, 7), ld(8, b"s"), ld(7, &ones)].concat();
    model(
        &[node("Reshape", &["x", "s"], &["y"], "n0")],
        &[tensor],
        &value_info("x", &[1, 4, 8, 8]),
        &value_info("y", &[1, 256]),
    )
}

/// `y = op(x[1, 2, 3, 4])` with one `ints` attribute `attribute` of `n` values, each `value`,
/// packed one byte per value when `value < 128`: a `Transpose` whose `perm` is far longer than
/// its rank, or a `Relu` carrying an attribute it does not define.
pub(crate) fn with_ints(op: &str, attribute: &str, n: usize, value: u8) -> Vec<u8> {
    let packed = vec![value; n];
    let ints = [ld(1, attribute.as_bytes()), vi(20, 7), ld(8, &packed)].concat();
    let body = [node(op, &["x"], &["y"], "n0"), ld(5, &ints)].concat();
    model(
        &[body],
        &[],
        &value_info("x", &[1, 2, 3, 4]),
        &value_info("y", &[4, 3, 2, 1]),
    )
}

/// A chain of `count` `Reshape` nodes over `[1, 256]`, every one folding the same shape `s =
/// [1, 256]` stored as packed `int64_data`: a legal graph whose folds, each 32 bytes, add up to
/// more than its document.
pub(crate) fn reshape_chain(count: usize) -> Vec<u8> {
    let nodes: Vec<Vec<u8>> = (0..count)
        .map(|i| {
            let input = if i == 0 {
                "x".to_owned()
            } else {
                format!("t{}", i - 1)
            };
            let output = if i + 1 == count {
                "y".to_owned()
            } else {
                format!("t{i}")
            };
            node("Reshape", &[&input, "s"], &[&output], &format!("n{i}"))
        })
        .collect();
    let shape = [vi(1, 2), vi(2, 7), ld(8, b"s"), ld(7, &[1, 0x80, 0x02])].concat();
    model(
        &nodes,
        &[shape],
        &value_info("x", &[1, 256]),
        &value_info("y", &[1, 256]),
    )
}

/// `y = Relu(x[1, n])` beside an unused `int16` initializer of `n` values whose `raw_data` is
/// `08 00` repeated: every two payload bytes a well-formed protobuf field.
pub(crate) fn relu_with_int16_constant(n: u64) -> Vec<u8> {
    let pairs = [0x08_u8, 0x00].repeat(usize::try_from(n).expect("a count"));
    let constant = [vi(1, n), vi(2, 5), ld(8, b"c"), ld(9, &pairs)].concat();
    model(
        &[node("Relu", &["x"], &["y"], "n0")],
        &[constant],
        &value_info("x", &[1, 4]),
        &value_info("y", &[1, 4]),
    )
}

/// `y = Transpose(x[1, 2, 3, 4])` whose `perm` is the identity permutation of `n` axes.
pub(crate) fn transpose_permutation(n: u64) -> Vec<u8> {
    let packed: Vec<u8> = (0..n).flat_map(varint).collect();
    let ints = [ld(1, b"perm"), vi(20, 7), ld(8, &packed)].concat();
    let body = [node("Transpose", &["x"], &["y"], "n0"), ld(5, &ints)].concat();
    model(
        &[body],
        &[],
        &value_info("x", &[1, 2, 3, 4]),
        &value_info("y", &[4, 3, 2, 1]),
    )
}
