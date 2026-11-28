// =============================================================================
// File: onnx_graph.rs
// Description: TF-P02-080 S2, the `onnx-graph` v1 codec against the accepted packet's goldens:
//              every golden head decodes, re-encodes byte for byte and charges its golden parse
//              charge; every mutation is refused with its golden rule; the grammar, the head cap
//              and the budget frontier (controls C1, C10, C11, C12, C13 of the S2 corpus).
// Example: cargo test -p tenta-execution-artifact --test onnx_graph
// =============================================================================

//! The fixtures under `tests/fixtures/onnx-graph/` are byte copies of the packet's
//! `goldens/s2-goldens.txt` and `goldens/heads/` (B1 D3 rule), pinned by their `MANIFEST.sha256`.
//! No test reads `evidence/`.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    ExecutionManifest, ONNX_GRAPH_GRAMMAR, ONNX_GRAPH_HEAD_CAP, OnnxGraphParseLimits,
    OnnxGraphRefusal, ProfileDescriptor, decode_onnx_graph_head, onnx_graph_body_hash,
    onnx_graph_identity,
};

const MANIFEST_SHA256: &str = "be700be1e2e5a3fcf4243352baec2894c6b753721e32ec0b115a37a269fd3bbe";
const FIXTURE_FILES: usize = 112;
/// The accepted grammar's SHA-256 (packet revision 4).
const GRAMMAR_SHA256: &str = "1243e26dcca4f2ff2897b830e42ded0b577d71a05aa532170696583e2bb253ed";

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/onnx-graph")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn sha(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn goldens() -> String {
    std::fs::read_to_string(dir().join("s2-goldens.txt")).expect("goldens")
}

fn profile() -> ProfileDescriptor {
    let text = goldens();
    let digest = text
        .lines()
        .find_map(|line| line.strip_prefix("schema_ref onnx-schema-table/1 sha256="))
        .expect("schema_ref line");
    let mut bytes = [0_u8; 32];
    for (index, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&digest[2 * index..2 * index + 2], 16).expect("hex");
    }
    ProfileDescriptor {
        name: "onnx-graph".to_owned(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body hash"),
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", 1).expect("schema"),
            bytes,
        ),
    }
}

fn charge_of(text: &str) -> OnnxGraphParseLimits {
    let inner = text
        .split("parse charge=(")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .expect("a parse charge");
    let numbers: Vec<u64> = inner
        .split(", ")
        .map(|value| value.parse().expect("number"))
        .collect();
    OnnxGraphParseLimits {
        objects: numbers[0],
        text_bytes: numbers[1],
        work: numbers[2],
        shape_slots: numbers[3],
    }
}

/// Every golden head: its file, its golden identity and its golden parse charge.
fn golden_heads() -> Vec<(String, String, OnnxGraphParseLimits)> {
    let text = goldens();
    let lines: Vec<&str> = text.lines().collect();
    let mut heads = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        if let Some(rest) = line.strip_prefix("  head file=heads/") {
            let file = rest.split(' ').next().expect("file").to_owned();
            let identity = lines[index - 1]
                .split("sha256=")
                .nth(1)
                .expect("identity")
                .to_owned();
            let parse = lines[index..]
                .iter()
                .find(|line| line.starts_with("  parse charge="))
                .expect("parse charge line");
            heads.push((file, identity, charge_of(parse)));
        } else if line.starts_with('g') && line.contains(" head bytes=") {
            let name = line.split(' ').next().expect("name");
            let identity = line
                .split("sha256=")
                .nth(1)
                .and_then(|rest| rest.split(' ').next())
                .expect("identity")
                .to_owned();
            heads.push((format!("{name}.bin"), identity, charge_of(line)));
        }
    }
    heads
}

fn golden_mutations() -> Vec<(String, String)> {
    goldens()
        .lines()
        .filter(|line| line.starts_with('m') && line.contains(" refused: "))
        .map(|line| {
            let name = line.split(' ').next().expect("name");
            let rule = line.split(" refused: ").nth(1).expect("rule");
            (format!("mutations/{name}.bin"), rule.to_owned())
        })
        .collect()
}

#[test]
fn the_fixture_copy_is_byte_identical_to_the_packet() {
    let manifest = std::fs::read(dir().join("MANIFEST.sha256")).expect("manifest");
    assert_eq!(sha(&manifest), MANIFEST_SHA256);
    let manifest = String::from_utf8(manifest).expect("utf-8");
    let mut listed = BTreeSet::new();
    for line in manifest.lines() {
        let (digest, file) = line.split_once("  ").expect("`<sha256>  <name>`");
        assert_eq!(
            sha(&std::fs::read(dir().join(file)).expect("file")),
            digest,
            "{file}"
        );
        listed.insert(file.to_owned());
    }
    assert_eq!(listed.len(), FIXTURE_FILES);
}

/// C1: the crate's grammar is the accepted text; `body_hash` is its content hash.
#[test]
fn c1_the_grammar_is_the_accepted_text() {
    assert_eq!(sha(ONNX_GRAPH_GRAMMAR.as_bytes()), GRAMMAR_SHA256);
    let body = onnx_graph_body_hash().expect("body hash");
    assert_eq!(body.domain().name(), "onnx-graph-grammar");
    assert_eq!(hex(body.digest()), GRAMMAR_SHA256);
    let golden = goldens();
    assert!(golden.contains(&format!(
        "body_hash onnx-graph-grammar/1 sha256={GRAMMAR_SHA256}"
    )));
    assert_eq!(ONNX_GRAPH_HEAD_CAP, 67_100_032);
}

/// C10 and C13: every golden head decodes under `V1`, re-encodes byte for byte, has its golden
/// identity, charges its golden parse charge (and `parse_work` reproduces the work), and its
/// embedded manifest decodes and re-encodes through the manifest codec.
#[test]
fn c10_c13_every_golden_head_round_trips() {
    let profile = profile();
    let heads = golden_heads();
    assert_eq!(heads.len(), 45);
    for (file, identity, charge) in heads {
        let bytes = std::fs::read(dir().join("heads").join(&file)).expect("head");
        let (head, usage) = decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED)
            .unwrap_or_else(|refusal| panic!("{file}: {refusal}"));
        assert_eq!(head.encode(), bytes, "{file}: round trip");
        assert_eq!(usage, charge, "{file}: parse charge");
        assert_eq!(head.parse_work(), usage.work, "{file}: parse work");
        assert_eq!(
            hex(onnx_graph_identity(&bytes).expect("identity").digest()),
            identity,
            "{file}"
        );
        let manifest = ExecutionManifest::decode(&head.manifest).expect("manifest codec");
        assert_eq!(
            manifest.encode().expect("re-encode"),
            head.manifest,
            "{file}: manifest"
        );
    }
}

/// C11: every mutation is refused with its golden rule, and refusing twice gives the same refusal.
#[test]
fn c11_every_mutation_is_refused_with_its_rule() {
    let profile = profile();
    let mutations = golden_mutations();
    assert_eq!(mutations.len(), 66);
    let mut rules = BTreeMap::new();
    for (file, rule) in mutations {
        let bytes = std::fs::read(dir().join("heads").join(&file)).expect("mutation");
        let first = decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED);
        let second = decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED);
        let refusal = first.err().unwrap_or_else(|| panic!("{file} was accepted"));
        assert_eq!(second.err(), Some(refusal.clone()), "{file}: stable");
        assert_eq!(refusal.to_string(), rule, "{file}");
        rules.insert(file, refusal);
    }
    assert!(
        rules
            .values()
            .all(|refusal| matches!(refusal, OnnxGraphRefusal::Grammar(_)))
    );
}

/// C12: YuNet's head under a limit one below its parse charge, in each category, is refused naming
/// that category; the exact charge passes.
#[test]
fn c12_the_parse_budget_frontier_on_yunet() {
    let profile = profile();
    let bytes = std::fs::read(dir().join("heads/yunet.bin")).expect("yunet head");
    let (_, usage) =
        decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED).expect("decodes");
    assert!(decode_onnx_graph_head(&bytes, &profile, &usage).is_ok());
    let names = ["objects", "text_bytes", "work", "shape_slots"];
    for (index, name) in names.iter().enumerate() {
        let mut limits = usage;
        let field = [
            &mut limits.objects,
            &mut limits.text_bytes,
            &mut limits.work,
            &mut limits.shape_slots,
        ]
        .into_iter()
        .nth(index)
        .expect("category");
        *field -= 1;
        match decode_onnx_graph_head(&bytes, &profile, &limits) {
            Err(OnnxGraphRefusal::Budget { category, .. }) => assert_eq!(category, *name),
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// A head past the cap is refused before anything else is read.
#[test]
fn a_head_past_the_cap_is_refused_first() {
    let profile = profile();
    let bytes = vec![0_u8; usize::try_from(ONNX_GRAPH_HEAD_CAP).expect("cap") + 1];
    assert_eq!(
        decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED).err(),
        Some(OnnxGraphRefusal::Grammar("13 head bytes cap".to_owned()))
    );
}

/// Grammar 1.5's order: a count over its cap is refused as the cap even when the bytes that
/// follow are also too few (p09's operation count set to 1,025 with one operation's bytes).
#[test]
fn a_count_over_its_cap_is_refused_before_the_remaining_bytes() {
    let profile = profile();
    let bytes = std::fs::read(dir().join("heads/p09_relu.bin")).expect("p09");
    let (head, _) =
        decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED).expect("p09");
    let mut section = head.section(2);
    section[..4].copy_from_slice(&1025_u32.to_le_bytes());
    // Re-frame section 2 with the forged count: the body keeps one operation's bytes only.
    let mut builder = tenta_execution_artifact::OnnxGraphHeadBuilder::new(0);
    for tag in 1..=10 {
        let body = if tag == 2 {
            section.clone()
        } else {
            head.section(tag)
        };
        builder.push(tag, &body).expect("in order");
    }
    let forged = builder.bytes().to_vec();
    assert_eq!(
        decode_onnx_graph_head(&forged, &profile, &OnnxGraphParseLimits::FIXED).err(),
        Some(OnnxGraphRefusal::Grammar(
            "4 count over its cap (operations)".to_owned()
        ))
    );
}

/// Grammar 8: the two rows of a state pair are one tensor. g04 with its state-out value and row
/// narrowed to `[2, 1, 64]` (same dtype and rank, other bounds) is refused by that rule.
#[test]
fn a_state_pair_of_two_shapes_is_refused() {
    use tenta_execution_artifact::{OnnxGraphDimension, onnx_graph_signature};
    let profile = profile();
    let bytes = std::fs::read(dir().join("heads/g04_state_pair_zeros.bin")).expect("g04");
    let (mut head, _) =
        decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED).expect("g04");
    let (row, value) = head.outputs[0];
    let mut row = row;
    row.min[2] = 64;
    row.max[2] = 64;
    head.outputs[0] = (row, value);
    head.values[value as usize].dimensions[2] = OnnxGraphDimension::Static(64);
    let rows: Vec<_> = head.outputs.iter().map(|(row, _)| *row).collect();
    head.signature = onnx_graph_signature(&head.inputs, &rows).expect("signature");
    let mut manifest = ExecutionManifest::decode(&head.manifest).expect("manifest");
    manifest.binding_schema_hash = head.signature.clone();
    head.manifest = manifest.encode().expect("manifest");
    assert_eq!(
        decode_onnx_graph_head(&head.encode(), &profile, &OnnxGraphParseLimits::FIXED).err(),
        Some(OnnxGraphRefusal::Grammar(
            "8 state pair rows are not the same tensor".to_owned()
        ))
    );
}

// ---- review H-1, M-1, M-2: cost, depth and untested rules ---------------------------------------

use std::time::{Duration, Instant};
use tenta_execution_artifact::{
    OnnxGraphDimension, OnnxGraphExpression, OnnxGraphField, OnnxGraphHead, OnnxGraphNode,
    OnnxGraphOperand, OnnxGraphRecord, OnnxGraphValue, onnx_graph_signature,
};

fn golden_head(name: &str) -> OnnxGraphHead {
    let bytes = std::fs::read(dir().join("heads").join(name)).expect("head");
    decode_onnx_graph_head(&bytes, &profile(), &OnnxGraphParseLimits::FIXED)
        .expect("a golden head")
        .0
}

/// Recomputes the header signature and the manifest's binding hash after the port rows changed.
fn resign(head: &mut OnnxGraphHead) {
    let rows: Vec<_> = head.outputs.iter().map(|(row, _)| *row).collect();
    head.signature = onnx_graph_signature(&head.inputs, &rows).expect("signature");
    let mut manifest = ExecutionManifest::decode(&head.manifest).expect("manifest");
    manifest.binding_schema_hash = head.signature.clone();
    head.manifest = manifest.encode().expect("manifest");
}

fn decode(head: &OnnxGraphHead) -> Result<OnnxGraphHead, OnnxGraphRefusal> {
    decode_onnx_graph_head(&head.encode(), &profile(), &OnnxGraphParseLimits::FIXED).map(|(h, _)| h)
}

fn refused(head: &OnnxGraphHead) -> String {
    decode(head).expect_err("refused").to_string()
}

/// g01 (a Relu over `x[S1 in [1,16],4,8,8]`) whose result's first extent is `chain`'s last
/// expression, appended after `Sym1`; the output row carries that expression's bounds.
fn g01_with_chain(chain: Vec<OnnxGraphExpression>, bounds: (u64, u64)) -> OnnxGraphHead {
    let mut head = golden_head("g01_symbolic_relu.bin");
    head.expressions.extend(chain);
    let last = head.expressions.len() as u32 - 1;
    head.values[1].dimensions[0] = OnnxGraphDimension::Expression(last);
    let (row, value) = head.outputs[0];
    let mut row = row;
    row.symbol[0] = 0;
    row.min[0] = bounds.0;
    row.max[0] = bounds.1;
    head.outputs[0] = (row, value);
    resign(&mut head);
    head
}

use OnnxGraphOperand::{Constant, Expression};

/// H-1, time: `E1 = Add(E0, 1)`, `Ei = Max(E(i-2), E(i-1))` up to i = 60 (a 1.6^i walk before the
/// fix) is accepted in well under a second.
#[test]
fn h1_a_fibonacci_chain_parses_in_linear_time() {
    let mut chain = vec![OnnxGraphExpression::Add(Expression(0), Constant(1))];
    for i in 2..=60_u32 {
        chain.push(OnnxGraphExpression::Max(
            Expression(i - 2),
            Expression(i - 1),
        ));
    }
    let head = g01_with_chain(chain, (2, 17));
    let start = Instant::now();
    decode(&head).expect("a valid head");
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "{:?}",
        start.elapsed()
    );
}

/// H-1, depth: `E1 = Add(E0, 1)`, `Ei = Max(E0, E(i-1))` up to the 65,536-expression cap (a
/// 65,535-deep chain; the review's `Add` chain overflowed a 2 MiB stack near 16,000) parses on a
/// 256 KiB stack.
#[test]
fn h1_a_chain_at_the_expression_cap_parses_on_a_small_stack() {
    let mut chain = vec![OnnxGraphExpression::Add(Expression(0), Constant(1))];
    for i in 2..65_536_u32 {
        chain.push(OnnxGraphExpression::Max(Expression(0), Expression(i - 1)));
    }
    let head = g01_with_chain(chain, (2, 17));
    let bytes = head.encode();
    let profile = profile();
    let start = Instant::now();
    let parsed = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            decode_onnx_graph_head(&bytes, &profile, &OnnxGraphParseLimits::FIXED).map(|_| ())
        })
        .expect("thread")
        .join()
        .expect("no stack overflow");
    assert_eq!(parsed, Ok(()));
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "{:?}",
        start.elapsed()
    );
}

/// M-1: 65,536 distinct records and 65,536 distinct symbols are refused (later rules) in linear
/// time, and a weight count past 4,096 is refused as soon as section 4 states it.
#[test]
fn m1_large_tables_are_refused_quickly() {
    let mut head = golden_head("a01_conv_relu_maxpool.bin");
    for i in 0..65_533_i64 {
        head.records.push(OnnxGraphRecord {
            operation: 0,
            fields: vec![OnnxGraphField::Int(i + 1_000)],
        });
    }
    let start = Instant::now();
    assert_eq!(refused(&head), "5 unreferenced attribute record");
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "{:?}",
        start.elapsed()
    );

    let mut head = golden_head("g01_symbolic_relu.bin");
    for symbol in 2..=65_536_u32 {
        head.expressions.push(OnnxGraphExpression::Symbol(symbol));
    }
    let start = Instant::now();
    assert_eq!(
        refused(&head),
        "6 expressions not in canonical post-order or unreferenced or equal"
    );
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "{:?}",
        start.elapsed()
    );

    let mut head = golden_head("a01_conv_relu_maxpool.bin");
    head.weight_count = 4_097;
    assert_eq!(refused(&head), "6 weight count over its cap");
}

/// R3: two byte-equal expressions, each referenced, are refused.
#[test]
fn r3_equal_expressions_are_refused() {
    let head = g01_with_chain(vec![OnnxGraphExpression::Symbol(1)], (1, 16));
    let mut head = head;
    // the output row of a bare symbol keeps the symbol id
    let (row, value) = head.outputs[0];
    let mut row = row;
    row.symbol[0] = 1;
    head.outputs[0] = (row, value);
    resign(&mut head);
    assert_eq!(
        refused(&head),
        "6 expressions not in canonical post-order or unreferenced or equal"
    );
}

/// R4: a NaN inside a list of floats (p11's `scales`) is refused.
#[test]
fn r4_nan_in_a_float_list_is_refused() {
    let mut head = golden_head("p11_resize_nearest_x2.bin");
    let record = &mut head.records[0];
    let scales = record
        .fields
        .iter_mut()
        .rev()
        .find_map(|field| match field {
            OnnxGraphField::Floats(values) if !values.is_empty() => Some(values),
            _ => None,
        })
        .expect("scales");
    scales[0] = 0x7fc0_0000;
    assert_eq!(refused(&head), "5 NaN float");
}

/// R5: a weight value with an expression dimension is refused (g05's weight, first extent `Sym1`).
#[test]
fn r5_a_weight_must_be_static() {
    let mut head = golden_head("g05_conv_expressions.bin");
    head.values[1].dimensions[0] = OnnxGraphDimension::Expression(0);
    assert_eq!(refused(&head), "6 weight value is not static");
}

/// R6: a value-dependent dimension on an output value that a node reads is refused (g02 with a
/// second node reading the NonZero result).
#[test]
fn r6_a_value_dependent_value_is_read_by_no_node() {
    let mut head = golden_head("g02_value_dependent_output.bin");
    head.values.push(OnnxGraphValue {
        dtype: 98,
        dimensions: vec![OnnxGraphDimension::Static(2)],
    });
    head.nodes.push(OnnxGraphNode {
        operation: 0,
        record: 0,
        operands: vec![1],
        results: vec![2],
    });
    assert_eq!(
        refused(&head),
        "6 value-dependent dimension off an unread output value"
    );
}

/// R8: one byte after the last record of any section is refused, naming that section.
#[test]
fn r8_bytes_after_the_last_record_of_each_section() {
    let head = golden_head("a01_conv_relu_maxpool.bin");
    let profile = profile();
    for tag in 1..=10_u32 {
        let mut builder = tenta_execution_artifact::OnnxGraphHeadBuilder::new(0);
        for section in 1..=10 {
            let mut body = head.section(section);
            if section == tag {
                body.push(0);
            }
            builder.push(section, &body).expect("in order");
        }
        let refusal =
            decode_onnx_graph_head(builder.bytes(), &profile, &OnnxGraphParseLimits::FIXED)
                .expect_err("refused");
        assert_eq!(
            refusal.to_string(),
            format!("1.5 bytes after the last record of section {tag}")
        );
    }
}

/// Confirmation review N-1: a field can be as small as four bytes (a one-letter spelling), so a
/// head whose last record holds `[Spelling("A")]` is valid, and the field-count check must not
/// refuse it.
#[test]
fn n1_a_one_letter_spelling_as_the_last_field_is_valid() {
    let mut head = golden_head("a01_conv_relu_maxpool.bin");
    let last = head.records.len() - 1;
    head.records[last].fields = vec![OnnxGraphField::Spelling("A".to_owned())];
    let bytes = head.encode();
    let (decoded, _) = decode_onnx_graph_head(&bytes, &profile(), &OnnxGraphParseLimits::FIXED)
        .expect("a valid head");
    assert_eq!(decoded.encode(), bytes);
}

/// Confirmation review N-1/N7: a field count that the bytes left cannot hold at four bytes a field
/// is refused before anything is reserved (a01's last record, emptied, then claiming one field).
#[test]
fn n7_a_field_count_past_the_bytes_left_is_refused() {
    let mut head = golden_head("a01_conv_relu_maxpool.bin");
    let last = head.records.len() - 1;
    head.records[last].fields = Vec::new();
    let mut section = head.section(3);
    let at = section.len() - 4;
    section[at..].copy_from_slice(&1_u32.to_le_bytes());
    let mut builder = tenta_execution_artifact::OnnxGraphHeadBuilder::new(0);
    for tag in 1..=10 {
        let body = if tag == 3 {
            section.clone()
        } else {
            head.section(tag)
        };
        builder.push(tag, &body).expect("in order");
    }
    let refusal = decode_onnx_graph_head(builder.bytes(), &profile(), &OnnxGraphParseLimits::FIXED)
        .expect_err("refused");
    assert_eq!(refusal.to_string(), "5 record operation or field count");
}

/// Confirmation review N-2: the post-order places an expression's operands in operand order when
/// both are first reached through it. `E3 = Add(E1, E2)` with `E1 = Add(E0, 1)` and
/// `E2 = Add(E0, 2)` is canonical; a walk that visited the second operand first would place E2
/// before E1 and refuse it.
#[test]
fn n2_operands_first_reached_through_one_expression_are_placed_in_order() {
    let chain = vec![
        OnnxGraphExpression::Add(Expression(0), Constant(1)),
        OnnxGraphExpression::Add(Expression(0), Constant(2)),
        OnnxGraphExpression::Add(Expression(1), Expression(2)),
    ];
    decode(&g01_with_chain(chain, (5, 35))).expect("canonical");
}
