// =============================================================================
// File: onnx_graph_program.rs
// Description: Controls C2, C8 (admission half) and C9 of the TF-P02-080 S3 packet: the shared
//              graph admission refuses every hostile head with the oracle's rule, and the work,
//              arena and plan figures of every case, graph and YuNet equal the oracle's goldens.
// Example: cargo test -p tenta-schedule --test onnx_graph_program
// =============================================================================

//! The fixtures under `tests/fixtures/s3-onnx/` are copies of the S3 packet's goldens pinned by
//! their `MANIFEST.sha256`; `s3-goldens.txt` differs from the packet's in one line, the Sigmoid
//! `registry` line naming decision S6-14's `sigmoid-6-s3-v2` CPU rule (`tenta-ir`'s
//! `c1_the_s3_golden_fixtures_name_the_same_registry` checks it).

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    OnnxGraphHead, OnnxGraphParseLimits, ProfileDescriptor, decode_onnx_graph_head,
    onnx_graph_body_hash,
};
use tenta_schedule::graph::{
    GRAPH_WORK_CAP, GraphRefusal, ONNX_SCHEMA_DIGESTS, RealizationTable, admit, plan,
};

/// The CPU realization table (contract 2.2), as the CPU backend states it.
const CPU: RealizationTable = RealizationTable {
    entries: &[
        ("Add", &[66, 80, 98], 1),
        ("Conv", &[66], 1),
        ("MaxPool", &[66], 1),
        ("Relu", &[66], 1),
        ("Sigmoid", &[66], 1),
        ("Reshape", &[66, 80, 98, 100], 1),
        ("Transpose", &[66, 80, 98, 100], 1),
        ("Identity", &[66, 80, 98, 100], 1),
        ("Resize", &[66, 80, 98, 100], 1),
    ],
    weight_dtypes: &[66, 80, 98, 100],
    port_dtypes: &[66, 80, 98, 100],
    profile: 7,
};

/// The CPU graph budget (decision S3-3), for the `ArenaCap` outcome of h32.
const MODEL_BUDGET: u64 = 1 << 30;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/s3-onnx")
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn profile() -> ProfileDescriptor {
    let digest: [u8; 32] = (0..32)
        .map(|i| {
            u8::from_str_radix(
                &"afa11847330fe7f87f9263ab3c3e288fc8a0286196f54df9c8913510db922f92"
                    [2 * i..2 * i + 2],
                16,
            )
            .expect("hex")
        })
        .collect::<Vec<_>>()
        .try_into()
        .expect("32");
    ProfileDescriptor {
        name: "onnx-graph".into(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body"),
        schema_ref: ContentHash::new(SchemaId::new("onnx-schema-table", 1).expect("id"), digest),
    }
}

fn decode(bytes: &[u8]) -> OnnxGraphHead {
    decode_onnx_graph_head(bytes, &profile(), &OnnxGraphParseLimits::FIXED)
        .expect("the oracle's heads parse")
        .0
}

fn goldens() -> String {
    String::from_utf8(read("s3-goldens.txt")).expect("utf8")
}

/// `key=value` pairs of a golden line.
fn fields(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .filter_map(|word| word.split_once('='))
        .collect()
}

/// The entries of a `TFS3PACK` file: label, head, weights.
fn pack(name: &str) -> Vec<(String, Vec<u8>, Vec<Vec<u8>>)> {
    let bytes = read(name);
    assert_eq!(&bytes[..8], b"TFS3PACK");
    let mut at = 8;
    let mut take = |n: usize| {
        let out = bytes[at..at + n].to_vec();
        at += n;
        out
    };
    let count = u32::from_le_bytes(take(4).try_into().expect("u32"));
    (0..count)
        .map(|_| {
            let n = u16::from_le_bytes(take(2).try_into().expect("u16")) as usize;
            let label = String::from_utf8(take(n)).expect("label");
            let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
            let head = take(n);
            let weights = u32::from_le_bytes(take(4).try_into().expect("u32"));
            let weights = (0..weights)
                .map(|_| {
                    let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
                    take(n)
                })
                .collect();
            (label, head, weights)
        })
        .collect()
}

fn outcome(refusal: GraphRefusal) -> String {
    let status = if refusal.is_unsupported() {
        "UNSUPPORTED"
    } else {
        "INVALID"
    };
    let at = match refusal {
        GraphRefusal::UnknownOperation { operation }
        | GraphRefusal::NotExecutable { operation } => {
            format!("operation {operation}")
        }
        GraphRefusal::RecordShape { record } => format!("record {record}"),
        GraphRefusal::RecordValue { record, field }
        | GraphRefusal::RecordNotAdmitted { record, field } => {
            format!("record {record} field {field}")
        }
        GraphRefusal::NodeArity { node }
        | GraphRefusal::DtypeMismatch { node }
        | GraphRefusal::DtypeNotRealized { node }
        | GraphRefusal::OperandShape { node }
        | GraphRefusal::ResultExtent { node }
        | GraphRefusal::ResultShape { node }
        | GraphRefusal::SymbolicShape { node }
        | GraphRefusal::WorkCap {
            node: Some(node), ..
        } => format!("node {node}"),
        GraphRefusal::WorkCap { node: None, .. } => "outputs".into(),
        GraphRefusal::WeightEncoding { weight } => format!("weight {weight}"),
        GraphRefusal::PortDtype { port } => format!("port {port}"),
        GraphRefusal::PlanCap => "plan".into(),
        GraphRefusal::StoredWidth { step, .. } => format!("step {step}"),
    };
    format!("{status} {} at {at}", refusal.rule())
}

#[test]
fn c0_the_fixtures_match_their_manifest() {
    let manifest = String::from_utf8(read("MANIFEST.sha256")).expect("utf8");
    let mut count = 0;
    for line in manifest.lines() {
        let (digest, path) = line.split_once("  ").expect("sha256sum line");
        let actual: [u8; 32] = Sha256::digest(read(path.trim_start_matches("./"))).into();
        let hex: String = actual.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, digest, "{path}");
        count += 1;
    }
    assert!(count > 100, "{count}");
}

#[test]
fn c2_the_schema_digest_constants_equal_the_ir_table() {
    // the table's entries in order, the wider Conv-11 after the entries of its own profile
    let mut entries: Vec<&tenta_ir::onnx_schema::OnnxSchemaEntry> =
        tenta_ir::onnx_schema::ONNX_SCHEMA_TABLE.iter().collect();
    let at = entries
        .iter()
        .rposition(|entry| entry.profile == 6)
        .map_or(0, |at| at + 1);
    entries.insert(at, tenta_ir::onnx_schema::conv_s2_entry());
    // the wider Resize-11 of profile 8, the latest, is the last
    entries.push(tenta_ir::onnx_schema::resize_s2_entry());
    assert_eq!(entries.len(), ONNX_SCHEMA_DIGESTS.len());
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };
    for (entry, (name, version, digest, profile)) in entries.iter().zip(&ONNX_SCHEMA_DIGESTS) {
        assert_eq!(entry.op_type, *name);
        assert_eq!(u64::from(*version), entry.since);
        assert_eq!(entry.profile, *profile, "{name}");
        let actual: [u8; 32] = Sha256::digest(entry.canonical_text().as_bytes()).into();
        assert_eq!(hex(&actual), hex(digest), "{name} of profile {profile}");
    }
}

#[test]
fn c9_every_case_has_the_golden_work_arena_and_plan_steps() {
    let text = goldens();
    let mut count = 0;
    for line in text.lines().filter(|l| l.starts_with("case ")) {
        let name = line.split_whitespace().nth(1).expect("name");
        let f = fields(line);
        let head = decode(&read(&format!("cases/{name}.head")));
        let program = admit(1, &head, &CPU, 1).unwrap_or_else(|r| panic!("{name}: {r:?}"));
        let arena = plan(&program, |_| 0).expect("plan");
        assert_eq!(program.work_per_request.to_string(), f["work"], "{name}");
        assert_eq!(arena.arena_bytes_per_seat.to_string(), f["arena"], "{name}");
        assert_eq!(arena.steps.to_string(), f["plan_steps"], "{name}");
        count += 1;
    }
    assert_eq!(count, 52);
}

#[test]
fn c8_every_hostile_head_meets_its_golden_outcome() {
    let text = goldens();
    let mut count = 0;
    for line in text.lines().filter(|l| l.starts_with("hostile ")) {
        let name = line.split_whitespace().nth(1).expect("name");
        let expected = line.split(" outcome ").nth(1).expect("outcome");
        let head = decode(&read(&format!("hostile/{name}.head")));
        let actual = match admit(1, &head, &CPU, 1) {
            Err(refusal) => outcome(refusal),
            Ok(program) => match plan(&program, |_| 0) {
                Err(refusal) => outcome(refusal),
                Ok(arena) if arena.arena_bytes_per_seat > MODEL_BUDGET => {
                    "UNSUPPORTED ArenaCap at plan".into()
                }
                Ok(arena) => format!(
                    "Ok work={} arena={}",
                    program.work_per_request, arena.arena_bytes_per_seat
                ),
            },
        };
        assert_eq!(actual, expected, "{name}");
        count += 1;
    }
    assert_eq!(count, 47);
}

fn graph_lines(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter(|l| l.starts_with("graph "))
        .map(|l| {
            (
                l.split_whitespace().nth(1).expect("label").to_owned(),
                l.to_owned(),
            )
        })
        .collect()
}

fn check_graph(label: &str, head: &[u8], line: &str) {
    let head = decode(head);
    match admit(1, &head, &CPU, 1) {
        Ok(program) => {
            let arena = plan(&program, |_| 0).expect("plan");
            let f = fields(line);
            assert_eq!(program.work_per_request.to_string(), f["work"], "{label}");
            assert_eq!(
                arena.arena_bytes_per_seat.to_string(),
                f["arena"],
                "{label}"
            );
        }
        Err(refusal) => {
            let expected = line.split(" outcome ").nth(1).unwrap_or("<none>");
            assert_eq!(outcome(refusal), expected, "{label}");
        }
    }
}

#[test]
fn c9_the_s1_s2_and_c21_graphs_have_the_golden_work_and_arena() {
    let lines = graph_lines(&goldens());
    let s1_s2 = pack("graphs/s1-s2.pack");
    assert_eq!(s1_s2.len(), 39);
    for (label, head, _) in &s1_s2 {
        check_graph(label, head, &lines[label]);
    }
    let c21_lines = graph_lines(&String::from_utf8(read("graphs/c21-runs.txt")).expect("utf8"));
    let c21 = pack("graphs/c21.pack");
    assert_eq!(c21.len(), 387);
    for (label, head, _) in &c21 {
        check_graph(label, head, &c21_lines[label]);
    }
}

#[test]
fn c9_yunet_has_the_golden_figures_and_the_per_call_bound() {
    let text = goldens();
    let line = text
        .lines()
        .find(|l| l.starts_with("yunet head "))
        .expect("yunet line");
    let f = fields(line);
    let head = decode(&read("yunet.bin"));
    let program = admit(1, &head, &CPU, 1).expect("admitted");
    let arena = plan(&program, |_| 0).expect("plan");
    assert_eq!(program.work_per_request.to_string(), f["work"]);
    assert_eq!(arena.arena_bytes_per_seat.to_string(), f["arena"]);
    assert_eq!(arena.steps.to_string(), f["plan_steps"]);
    // P2: 183 requests per call fit 2^36 work units, 184 do not.
    let most = GRAPH_WORK_CAP / program.work_per_request;
    assert_eq!(most, 183);
    assert!(admit(1, &head, &CPU, 183).is_ok());
    assert_eq!(
        admit(1, &head, &CPU, 184),
        Err(GraphRefusal::WorkCap {
            node: None,
            per_call: true
        })
    );
}

#[test]
fn a_workspace_slot_is_planned_beside_the_results() {
    let head = decode(&read("yunet.bin"));
    let program = admit(1, &head, &CPU, 1).expect("admitted");
    let without = plan(&program, |_| 0).expect("plan");
    let with = plan(&program, |_| 1).expect("plan");
    assert!(with.arena_bytes_per_seat >= without.arena_bytes_per_seat + 64);
}

/// h45 with every shape entry `0` (`[0, 0, 0, 0]` on `[2, 3, 4]`, declared `[2, 3, 4, 1]`): the
/// element count matches only if the `0` past the input's rank were read as 1, so this head pins
/// the "a `0` past the rank refuses" rule on its own (implementation review LOW-4, mutant M4).
#[test]
fn a_reshape_zero_past_the_rank_is_refused_even_when_the_count_would_match() {
    use tenta_execution_artifact::{
        ExecutionManifest, OnnxGraphDimension, OnnxGraphField, onnx_graph_signature,
    };
    let mut head = decode(&read("hostile/h45_reshape_zero_past_rank.head"));
    let mut replaced = 0;
    for record in &mut head.records {
        for field in &mut record.fields {
            if *field == OnnxGraphField::Ints(vec![6, 0, 0, 0]) {
                *field = OnnxGraphField::Ints(vec![0, 0, 0, 0]);
                replaced += 1;
            }
        }
    }
    assert_eq!(replaced, 1, "h45's shape field");
    let (row, value) = head.outputs[0];
    let declared = [2_u64, 3, 4, 1];
    head.values[value as usize].dimensions = declared
        .iter()
        .map(|d| OnnxGraphDimension::Static(*d))
        .collect();
    let mut row = row;
    row.min[..4].copy_from_slice(&declared);
    row.max[..4].copy_from_slice(&declared);
    head.outputs[0].0 = row;
    head.signature = onnx_graph_signature(&head.inputs, &[row]).expect("signature");
    let mut manifest = ExecutionManifest::decode(&head.manifest).expect("manifest");
    manifest.binding_schema_hash = head.signature.clone();
    head.manifest = manifest
        .with_derived_hashes()
        .expect("derived")
        .encode()
        .expect("encoded");
    let head = decode(&head.encode());
    let refusal = admit(1, &head, &CPU, 1).expect_err("refused");
    assert_eq!(outcome(refusal), "INVALID OperandShape at node 0");
}

/// **A linear Resize is admitted from version 8, by a table of that version** (ADR-0045 amendment of 2026-12-01, the
/// linear Resize): the head names the wider Resize-11, its node is `linear` and counts four taps a result element; a
/// table that stops below version 8 does not realize it, and neither does any table in an integer type. The nearest
/// record under the same head is the node it always was.
/// **Mutations caught:** the wider entry known below version 8, or the narrow one at it; the linear node planned as a
/// nearest one; a backend below version 8 admitting it; its work counted as one read an element.
#[test]
fn a_linear_resize_is_admitted_from_version_eight_by_a_table_of_it() {
    use tenta_execution_artifact::OnnxGraphField::Spelling;
    use tenta_schedule::graph::{GPU_F32_REALIZATIONS, GraphOp};
    let latest = CPU.at(8);
    let mut head = decode(&read("cases/resize01_x2_yunet.head"));
    let nearest_at_one = admit(1, &head, &CPU, 1).expect("the fixture");
    // version 8 names the wider entry, and only it
    assert_eq!(
        admit(8, &head, &latest, 1).err(),
        Some(GraphRefusal::UnknownOperation { operation: 0 })
    );
    let narrow = head.operations[0].schema;
    let wide = ONNX_SCHEMA_DIGESTS
        .iter()
        .rfind(|entry| entry.0 == "Resize")
        .expect("the wider Resize")
        .2;
    head.operations[0].schema = wide;
    assert_eq!(
        admit(7, &head, &latest, 1).err(),
        Some(GraphRefusal::UnknownOperation { operation: 0 })
    );
    let nearest = admit(8, &head, &latest, 1).expect("the nearest record at version 8");
    assert_eq!(nearest.nodes, nearest_at_one.nodes);
    assert_eq!(nearest.work_per_request, nearest_at_one.work_per_request);
    let GraphOp::Resize { scales, linear } = &nearest.nodes[0].op else {
        panic!("{:?}", nearest.nodes[0].op);
    };
    assert!(!linear);

    // the linear record
    let record = head.nodes[0].record as usize;
    head.records[record].fields[0] = Spelling("half_pixel".to_owned());
    head.records[record].fields[4] = Spelling("linear".to_owned());
    head.records[record].fields[5] = Spelling("round_prefer_floor".to_owned());
    let program = admit(8, &head, &latest, 1).expect("the linear record");
    assert_eq!(
        program.nodes[0].op,
        GraphOp::Resize {
            scales: scales.clone(),
            linear: true
        }
    );
    assert_eq!(program.dims, nearest.dims);
    assert_eq!(program.work_per_request, 4 * nearest.work_per_request);
    assert_eq!(plan(&program, |_| 0).expect("plan").steps, 1);

    // a table below version 8 runs the nearest Resize alone: the CPU's as it was, and the GPUs' shared one
    assert_eq!(GPU_F32_REALIZATIONS.profile, 7);
    for table in [CPU, GPU_F32_REALIZATIONS] {
        assert_eq!(
            admit(8, &head, &table, 1).err(),
            Some(GraphRefusal::DtypeNotRealized { node: 0 }),
        );
    }
    // who runs it on a card: the backends of one table, which names the registry's backends
    use tenta_schedule::graph::{
        AMD_QUEUE_BACKEND_ID, APPLE_GRAPH_BACKEND_ID, NVIDIA_GRAPH_BACKEND_ID,
        RESIZE_LINEAR_BACKENDS, backend_realizations,
    };
    assert_eq!(
        RESIZE_LINEAR_BACKENDS.to_vec(),
        tenta_ir::onnx_registry::RESIZE_LINEAR_GPU_CLASSES
            .iter()
            .map(|(backend, _)| *backend)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        RESIZE_LINEAR_BACKENDS,
        [
            AMD_QUEUE_BACKEND_ID,
            NVIDIA_GRAPH_BACKEND_ID,
            APPLE_GRAPH_BACKEND_ID
        ]
    );
    for backend in [
        AMD_QUEUE_BACKEND_ID,
        NVIDIA_GRAPH_BACKEND_ID,
        APPLE_GRAPH_BACKEND_ID,
    ] {
        let admitted = admit(8, &head, &backend_realizations(backend), 1);
        if RESIZE_LINEAR_BACKENDS.contains(&backend) {
            assert_eq!(
                admitted.expect("a backend of the table").nodes,
                program.nodes
            );
        } else {
            assert_eq!(
                admitted.err(),
                Some(GraphRefusal::DtypeNotRealized { node: 0 }),
                "{backend}"
            );
        }
    }
    // an integer plane is not interpolated, though the table copies a nearest Resize of it
    let mut integers = head.clone();
    for value in &mut integers.values {
        value.dtype = 80;
    }
    assert_eq!(
        admit(8, &integers, &latest, 1).err(),
        Some(GraphRefusal::DtypeNotRealized { node: 0 })
    );
    integers.records[record].fields[0] = Spelling("asymmetric".to_owned());
    integers.records[record].fields[4] = Spelling("nearest".to_owned());
    integers.records[record].fields[5] = Spelling("floor".to_owned());
    assert!(admit(8, &integers, &latest, 1).is_ok());
    // and below version 8 the record itself is refused, under either entry
    head.operations[0].schema = narrow;
    assert_eq!(
        admit(7, &head, &latest, 1).err(),
        Some(GraphRefusal::RecordNotAdmitted { record, field: 0 })
    );
}
