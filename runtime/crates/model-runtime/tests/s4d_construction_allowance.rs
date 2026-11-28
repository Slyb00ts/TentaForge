// =============================================================================
// File: s4d_construction_allowance.rs
// Description: TF-P02-080 S4d construction review: every limit of `OnnxGraphAllowance` refuses
//              where it is counted — the reader's wire fields, the construction budget's objects,
//              text bytes and shape slots, the head cap and the materialization cap — exactly one
//              unit past the figure the same document uses, and admits that figure.
// Example: cargo test -p tenta-model-runtime --test s4d_construction_allowance
// =============================================================================

//! The documents are the committed S2 corpus file `a01_conv_relu_maxpool` and synthetic ONNX files
//! written here with the S2 generator's own field layout (`corpus/generate.py`): `Add` of an input
//! and a weight stored as `raw_data` or as packed `float_data`, and `Reshape` whose shape operand
//! is stored as `raw_data` or as packed `int64_data`.

use tenta_graph::{ConstructionBudget, ConstructionCharge, ConstructionCharges};
use tenta_model_formats::onnx::{
    ModelBudget, OnnxBudget, OnnxGraphLimits, OnnxLimits, ProtoLimits, read_model,
};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};

// ---- a minimal ONNX writer, field for field the S2 generator's ------------------------------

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

const FLOAT_DTYPE: u64 = 1;
const INT64: u64 = 7;

fn value_info(name: &str, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
    let tensor_type = [vi(1, FLOAT_DTYPE), ld(2, &shape)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}

fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut body: Vec<u8> = inputs.iter().flat_map(|i| ld(1, i.as_bytes())).collect();
    body.extend(outputs.iter().flat_map(|o| ld(2, o.as_bytes())));
    [body, ld(3, b"n0"), ld(4, op.as_bytes())].concat()
}

/// A `TensorProto` whose payload is `raw_data` (`typed == None`) or the typed field `typed`,
/// packed.
fn tensor(name: &str, dtype: u64, dims: &[u64], payload: &[u8], typed: Option<u64>) -> Vec<u8> {
    let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
    body.extend(vi(2, dtype));
    body.extend(ld(8, name.as_bytes()));
    body.extend(ld(typed.unwrap_or(9), payload));
    body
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

/// `y = x + w` over `[1, n]`, the weight as `raw_data` or packed `float_data`.
fn add(n: u64, typed: bool) -> Vec<u8> {
    let weight: Vec<u8> = (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect();
    model(
        &[node("Add", &["x", "w"], &["y"])],
        &[tensor(
            "w",
            FLOAT_DTYPE,
            &[1, n],
            &weight,
            typed.then_some(4),
        )],
        &value_info("x", &[1, n]),
        &value_info("y", &[1, n]),
    )
}

/// `y = Reshape(x[1, 4, 8, 8], [1, 256])`, the shape as `raw_data` or packed `int64_data`.
fn reshape(typed: bool) -> Vec<u8> {
    let payload = if typed {
        [varint(1), varint(256)].concat()
    } else {
        [1_i64.to_le_bytes(), 256_i64.to_le_bytes()].concat()
    };
    model(
        &[node("Reshape", &["x", "s"], &["y"])],
        &[tensor("s", INT64, &[2], &payload, typed.then_some(7))],
        &value_info("x", &[1, 4, 8, 8]),
        &value_info("y", &[1, 256]),
    )
}

fn a01() -> Vec<u8> {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2-onnx/corpus/a01_conv_relu_maxpool.onnx"
    ))
    .expect("the corpus file")
}

// ---- figures the same document uses ---------------------------------------------------------

/// The wire fields the reader counts for `bytes`, read independently with the default limits.
fn fields_read(bytes: &[u8]) -> u64 {
    let mut budget = ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).expect("limits"),
        OnnxGraphLimits::default(),
    );
    read_model(bytes, "model.onnx", &[], &mut budget).expect("the reader admits");
    budget.tensors.wire.usage.fields
}

/// What a whole construction under `allowance` ends with: `Ok` with its construction usage and
/// head length, or the refusal (prepare's, or the construction's cause) as text.
fn construct(
    bytes: &[u8],
    allowance: &OnnxGraphAllowance,
) -> Result<(ConstructionCharge, u64), String> {
    let mut construction =
        prepare_onnx_graph(bytes, Vec::new(), allowance).map_err(|e| format!("{e:?}"))?;
    let built = build_onnx_graph(&mut construction);
    let usage = ConstructionCharges::usage(construction.body().charges());
    match built {
        Ok(()) => {
            let head = construction.result().expect("the artifact").head().len() as u64;
            Ok((usage, head))
        }
        Err(stop) => Err(format!("{stop:?} {:?}", construction.cause())),
    }
}

/// One limit one unit below `used`: refused with `expected` in its text; at `used`: admitted.
fn exact(
    bytes: &[u8],
    label: &str,
    used: u64,
    expected: &str,
    with: impl Fn(&mut OnnxGraphAllowance, u64),
) {
    let mut allowance = OnnxGraphAllowance::DEFAULT;
    with(&mut allowance, used);
    assert!(
        construct(bytes, &allowance).is_ok(),
        "{label}: the used figure {used} is admitted"
    );
    with(&mut allowance, used - 1);
    let refused = construct(bytes, &allowance).expect_err(label);
    assert!(refused.contains(expected), "{label}: {refused}");
}

/// **Every allowance limit refuses where it is counted** (S4d construction review): the reader's
/// fields, the construction's objects, text bytes and shape slots, and the head, each at exactly
/// the figure the same document uses and one below it, on a committed corpus file and on a
/// synthetic 4 MiB `Add`.
///
/// **Mutation.** Ignore any one allowance field in `prepare_onnx_graph` (the reader's default
/// fields, the default construction limits, the default head cap): its one-below case builds.
#[test]
fn every_allowance_limit_refuses_where_it_is_counted() {
    for (label, bytes) in [("a01", a01()), ("add-4MiB", add(1 << 20, false))] {
        let (usage, head) = construct(&bytes, &OnnxGraphAllowance::DEFAULT).expect("builds");
        assert!(usage.objects > 0 && usage.text_bytes > 0 && usage.shape_slots > 0);
        let fields = fields_read(&bytes);
        exact(&bytes, label, fields, "Limit(\"fields\")", |a, f| {
            a.fields = f
        });
        exact(&bytes, label, usage.objects, "Budget", |a, o| {
            a.construction.objects = o;
        });
        exact(&bytes, label, usage.text_bytes, "Budget", |a, t| {
            a.construction.text_bytes = t;
        });
        exact(&bytes, label, usage.shape_slots, "Budget", |a, s| {
            a.construction.shape_slots = s;
        });
        exact(&bytes, label, head, "ArtifactLimit", |a, h| {
            a.head_bytes = h
        });
    }
    // No limit is ever raised past the construction budget's own.
    let mut raised = OnnxGraphAllowance::DEFAULT;
    raised.construction = ConstructionCharge::new(u64::MAX, u64::MAX, u64::MAX, u64::MAX);
    raised.fields = u64::MAX;
    raised.head_bytes = u64::MAX;
    assert!(construct(&a01(), &raised).is_ok());
    assert_eq!(
        OnnxGraphAllowance::DEFAULT.construction,
        ConstructionBudget::DEFAULT_LIMITS
    );
}

/// **Only typed payloads and folded operands are materialized, each at its declared length**
/// (S4d construction review): a 4 MiB `raw_data` weight builds with a materialization cap of
/// zero (it is borrowed from the document); a 1 MiB weight as packed `float_data` needs exactly
/// its 1 MiB and refuses `MaterializedBytes` one byte short; a folded `Reshape` shape needs its
/// element vector (16 B) from `raw_data` and that vector plus its materialized payload (32 B) from
/// `int64_data`.
///
/// **Mutation.** Skip the admission at the weight site or the fold site, or admit a typed fold
/// once: a one-byte-short case builds.
#[test]
fn only_typed_payloads_and_folded_operands_are_materialized() {
    let cap = |bytes: u64| {
        let mut allowance = OnnxGraphAllowance::DEFAULT;
        allowance.materialized_bytes = bytes;
        allowance
    };
    let raw = add(1 << 20, false);
    assert!(construct(&raw, &cap(0)).is_ok(), "a raw weight is borrowed");
    // Packed typed values count against the reader's one million values: 256 Ki floats.
    let typed = add(1 << 18, true);
    let built = construct(&typed, &cap(1 << 20));
    assert!(built.is_ok(), "{built:?}");
    let refused = construct(&typed, &cap((1 << 20) - 1)).expect_err("one byte short");
    assert!(
        refused.contains("MaterializedBytes { weight: 0 }"),
        "{refused}"
    );
    assert!(construct(&reshape(false), &cap(16)).is_ok());
    let refused = construct(&reshape(false), &cap(15)).expect_err("one byte short");
    assert!(
        refused.contains("MaterializedBytes { node: 0 }"),
        "{refused}"
    );
    assert!(construct(&reshape(true), &cap(32)).is_ok());
    let refused = construct(&reshape(true), &cap(31)).expect_err("one byte short");
    assert!(
        refused.contains("MaterializedBytes { node: 0 }"),
        "{refused}"
    );
}

/// `y = op(x[1, 2, 3, 4])` with one `ints` attribute `name` holding `values`, packed.
fn with_ints(op: &str, name: &str, values: &[u64]) -> Vec<u8> {
    let packed: Vec<u8> = values.iter().flat_map(|v| varint(*v)).collect();
    let attribute = [ld(1, name.as_bytes()), vi(20, 7), ld(8, &packed)].concat();
    model(
        &[[node(op, &["x"], &["y"]), ld(5, &attribute)].concat()],
        &[],
        &value_info("x", &[1, 2, 3, 4]),
        &value_info("y", &[4, 3, 2, 1]),
    )
}

/// `count` `Reshape` nodes over `[1, 256]`, each folding the same `int64_data` shape `[1, 256]`.
fn reshape_chain(count: usize) -> Vec<u8> {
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
            node("Reshape", &[&input, "s"], &[&output])
        })
        .collect();
    let payload = [varint(1), varint(256)].concat();
    model(
        &nodes,
        &[tensor("s", INT64, &[2], &payload, Some(7))],
        &value_info("x", &[1, 256]),
        &value_info("y", &[1, 256]),
    )
}

/// The materialization bound of `bytes`' own pre-scan.
fn bound(bytes: &[u8]) -> u64 {
    tenta_model_runtime::onnx_materialization_bound(&tenta_model_formats::onnx::scan_onnx_wire(
        bytes, 32,
    ))
}

/// **An `ints` attribute is admitted at its copies before it is materialized** (S4d construction
/// review, round 3, F1): a `Transpose` `perm` of four values needs four eight-byte copies of each,
/// 128 bytes, and refuses `MaterializedBytes` one byte short; that is exactly its document's
/// bound. A `Relu` carrying 1,000 values under an attribute it does not define is refused by name
/// with no allowance at all: the values are counted, not stored, before the name is checked.
///
/// **Mutation.** Admit one copy, or materialize the list before the unknown-attribute check
/// against the allowance: a literal or the `Relu` refusal below changes.
#[test]
fn an_ints_attribute_is_admitted_at_its_copies_before_it_is_materialized() {
    let cap = |bytes: u64| {
        let mut allowance = OnnxGraphAllowance::DEFAULT;
        allowance.materialized_bytes = bytes;
        allowance
    };
    let transpose = with_ints("Transpose", "perm", &[3, 2, 1, 0]);
    assert_eq!(bound(&transpose), 128);
    assert!(construct(&transpose, &cap(128)).is_ok());
    let refused = construct(&transpose, &cap(127)).expect_err("one byte short");
    assert!(
        refused.contains("MaterializedBytes { op_type: \"Transpose\", attribute: \"perm\" }"),
        "{refused}"
    );
    let bogus = with_ints("Relu", "bogus", &[1; 1_000]);
    let refused = construct(&bogus, &cap(0)).expect_err("Relu defines no attribute");
    assert!(
        refused.contains("UnknownAttribute { op_type: \"Relu\", attribute: \"bogus\" }"),
        "{refused}"
    );
}

/// **A fold's bytes are held only while its node is inferred** (S4d construction review, round
/// 3, F5): three `Reshape` nodes folding the same typed two-value shape build within one fold's
/// 32 bytes — the shape's elements and its materialized payload — and refuse one byte short; the
/// document's bound funds that. The bound is `32 × attribute ints + 2 × (8 × tensor varints +
/// fixed bytes) + raw bytes`, literally.
///
/// **Mutation.** Keep a fold's bytes admitted after its node, or give back the vector with the
/// payload: the chain refuses at 32, or builds at 31.
#[test]
fn a_folds_bytes_are_held_only_while_its_node_is_inferred() {
    let cap = |bytes: u64| {
        let mut allowance = OnnxGraphAllowance::DEFAULT;
        allowance.materialized_bytes = bytes;
        allowance
    };
    let chain = reshape_chain(3);
    assert_eq!(bound(&chain), 32);
    assert!(construct(&chain, &cap(32)).is_ok());
    let refused = construct(&chain, &cap(31)).expect_err("one byte short");
    assert!(
        refused.contains("MaterializedBytes { node: 0 }"),
        "{refused}"
    );
    let scan = tenta_model_formats::onnx::OnnxWireScan {
        fields: 9,
        attribute_ints: 1,
        tensor_varints: 2,
        tensor_fixed_bytes: 3,
        raw_bytes: 5,
    };
    assert_eq!(
        tenta_model_runtime::onnx_materialization_bound(&scan),
        32 + 2 * (16 + 3) + 5
    );
    let huge = tenta_model_formats::onnx::OnnxWireScan {
        attribute_ints: u64::MAX,
        ..scan
    };
    assert_eq!(
        tenta_model_runtime::onnx_materialization_bound(&huge),
        u64::MAX
    );
}
