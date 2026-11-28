// =============================================================================
// File: s2_onnx_graph.rs
// Description: TF-P02-080 slice S2 (B3 and the `onnx-graph` v1 artifact for YuNet) on the accepted
//              packet's corpus: controls C0-C21 of corpus.md, each outcome, event list, charge,
//              head, identity, signature and snapshot asserted against the oracle's goldens.
// Example: cargo test -p tenta-model-runtime --features fixture --test s2_onnx_graph
// =============================================================================
#![cfg(feature = "fixture")]

//! The fixtures under `tests/fixtures/s2-onnx/` are byte copies of the accepted packet
//! (`evidence/TF-P02-080/s2-yunet-b3-readiness-20261005/`: `corpus/`, `goldens/s2-goldens.txt`, the
//! producer heads of `goldens/heads/`) and of the 600 graphs the oracle's C21 generator writes
//! (`S2_ORACLE_WRITE_C21`), pinned by their `MANIFEST.sha256`. The S1 positive corpus is read from
//! the S1 fixture copy. No test reads `evidence/`. YuNet is read in place at its pinned SHA-256 and
//! its controls skip with a named reason when it is absent.

mod b1_support;

use b1_support::{charge, fixture_dir, verify_manifest};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tenta_device::plugin::graph::{graph_signature_hash, graph_snapshot_hash};
use tenta_device::plugin::repr::{ContentHashRepr, GraphPortRepr, ProfileRefRepr};
use tenta_execution_artifact::{
    OnnxGraphDimension, OnnxGraphHead, OnnxGraphParseLimits, OnnxGraphPortRow, ProfileDescriptor,
    chunk_leaves, decode_onnx_graph_head,
};
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionChargeEvent, ConstructionChargeRequest,
    ConstructionChargeSite, ConstructionCharges, ConstructionPhase,
};
use tenta_ir::onnx_schema::ONNX_SCHEMA_TABLE;
use tenta_model_formats::onnx::{
    ModelBudget, ModelDocument, OnnxBudget, OnnxError, OnnxGraphLimits, OnnxLimits, ProtoLimits,
    read_model,
};
use tenta_model_runtime::{
    ArtifactStage, CanonicalTensorMapping, CanonicalTensorName, ComponentId, ComponentKind,
    ManifestStage, MappedStage, ModelComponentRef, ModelGraphCauseView, ModelGraphConstruction,
    ModelGraphOutcome, ModelLoadBody, ModelLoadBudget, ModelLoadCauseView, ModelLoadInterrupted,
    ModelLoadPurpose, ModelMappingInput, OnnxArtifactRefusal, OnnxGraphArtifact,
    OnnxGraphBuildPartial, OnnxGraphBuildRefusal, OnnxGraphBuilder, OnnxInferenceRefusal,
    OnnxInferredNode, OnnxPortList, OnnxSchemaBuildRefusal, OnnxSchemaRefusalKind,
    OnnxSourceConstruction, OnnxWeightSource, RegistryStage, TensorRegistry, WeightArtifactSource,
    onnx_graph_profile,
};

/// SHA-256 of `tests/fixtures/s2-onnx/MANIFEST.sha256`.
const S2_MANIFEST_SHA256: &str = "eaa4da19bfcffe4622e7572244abe4d0f63c7c67ce61329e39f7d7f3ceb0bf99";
/// 79 corpus files and `specialisations.txt`, the goldens, 40 producer heads, and the C21 set
/// (600 graphs, their bindings and their outcome lines).
const S2_FIXTURE_FILES: usize = 723;

const DEFAULT: ConstructionCharge = ConstructionBudget::DEFAULT_LIMITS;

/// YuNet, vendored in the repository (TF-P02-080 S3, decision S3-8; MIT, notice in
/// `THIRD_PARTY_NOTICES.md`).
const YUNET_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/models/face_detection_yunet_2023mar.onnx"
);
const YUNET_SHA256: &str = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4";

/// The two corpus files today's reader refuses (control C0): their B3 rule is unreachable through
/// the reader, and b54 is read under a raised `tensors` limit.
const READER_REFUSED: [(&str, &str); 2] = [
    (
        "b41_input_shape_absent",
        "Schema(\"top-level IO type and shape\")",
    ),
    ("b54_weights_over_cap", "Limit(\"tensors\")"),
];

fn dir() -> PathBuf {
    fixture_dir("s2-onnx")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn budget(tensors: u64) -> ModelBudget {
    let limits = OnnxLimits {
        tensors,
        ..OnnxLimits::default()
    };
    ModelBudget::new(
        OnnxBudget::new(limits, ProtoLimits::default()).expect("budget"),
        OnnxGraphLimits::default(),
    )
}

fn tensors_limit(name: &str) -> u64 {
    if name.starts_with("b54") {
        8192
    } else {
        OnnxLimits::default().tensors
    }
}

fn document<'a>(bytes: &'a [u8], name: &str) -> ModelDocument<'a> {
    read_model(bytes, "model.onnx", &[], &mut budget(tensors_limit(name)))
        .expect("the reader admits it")
}

fn converted<'a>(bytes: &'a [u8], name: &str) -> OnnxSourceConstruction<'a> {
    let mut construction = OnnxSourceConstruction::holding(document(bytes, name));
    OnnxWeightSource::of(&mut construction).expect("the converter admits it");
    construction
}

fn component(source: &OnnxSourceConstruction<'_>) -> ModelComponentRef {
    let source = source.completed().expect("a completed source");
    ModelComponentRef::new(
        ComponentId::parse("s2-onnx", 1).expect("component id"),
        ComponentKind::Target,
        source.artifact_hash().clone(),
        1,
        source.format().clone(),
    )
}

fn mapping(bytes: &[u8], name: &str) -> CanonicalTensorMapping {
    let mut body = ModelLoadBody::prepare(
        converted(bytes, name),
        ModelLoadPurpose::RegistryOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    TensorRegistry::of(&mut body).expect("registry");
    let names: Vec<String> = body
        .registry()
        .expect("registry")
        .names()
        .cloned()
        .collect();
    let mut mapping = CanonicalTensorMapping::new();
    for (index, tensor) in names.iter().enumerate() {
        mapping
            .map(
                CanonicalTensorName::new(&format!("t{index}")).expect("canonical"),
                tensor,
            )
            .expect("mapping entry");
    }
    mapping
}

type Graph<'s> = ModelGraphConstruction<OnnxGraphBuilder<'s>>;

fn construction<'a>(
    bytes: &'a [u8],
    name: &str,
    builder: OnnxGraphBuilder<'a>,
    lender: ModelLoadBudget,
) -> Graph<'a> {
    let source = converted(bytes, name);
    let component = component(&source);
    ModelGraphConstruction::prepare(
        source,
        component,
        ModelMappingInput::Explicit(mapping(bytes, name)),
        Vec::new(),
        builder,
        OnnxGraphBuildPartial::new(),
        lender,
    )
}

fn run(construction: &mut Graph<'_>) -> Result<(), ModelLoadInterrupted> {
    ArtifactStage::of(construction.stage_body())
        .and_then(ArtifactStage::bind)
        .and_then(ManifestStage::registry)
        .and_then(RegistryStage::map)
        .expect("the common phases return");
    MappedStage::build(construction)
}

// ---- the goldens ------------------------------------------------------------------------------

fn goldens() -> String {
    std::fs::read_to_string(dir().join("s2-goldens.txt")).expect("goldens")
}

/// Whether a goldens line opens a case block: `<case> sha256=…` for a corpus case or YuNet.
fn case_name(line: &str) -> Option<&str> {
    let (name, rest) = line.split_once(' ')?;
    let corpus = name.len() > 4
        && matches!(name.as_bytes().first(), Some(b'a' | b'b' | b'p'))
        && name
            .as_bytes()
            .get(1..3)
            .is_some_and(|digits| digits.iter().all(u8::is_ascii_digit))
        && name.as_bytes().get(3) == Some(&b'_');
    ((corpus || name == "yunet") && rest.starts_with("sha256=")).then_some(name)
}

/// The golden block of each case: its lines after the name line.
fn blocks() -> BTreeMap<String, Vec<String>> {
    let text = goldens();
    let mut blocks: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        if let Some(name) = case_name(line) {
            current = Some(name.to_owned());
            blocks.insert(name.to_owned(), Vec::new());
        } else if line.starts_with("  ") {
            if let Some(lines) = current.as_ref().and_then(|name| blocks.get_mut(name)) {
                lines.push(line.to_owned());
            }
        } else {
            current = None;
        }
    }
    blocks
}

fn bindings_of(path: &std::path::Path) -> BTreeMap<String, Vec<(String, u64)>> {
    let text = std::fs::read_to_string(path).expect("specialisations");
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let mut words = line.split(' ');
            let file = words
                .next()
                .expect("file")
                .trim_end_matches(".onnx")
                .to_owned();
            let pairs = words
                .map(|pair| {
                    let (symbol, value) = pair.rsplit_once('=').expect("symbol=value");
                    (symbol.to_owned(), value.parse().expect("value"))
                })
                .collect();
            (file, pairs)
        })
        .collect()
}

// ---- the observed lines -----------------------------------------------------------------------

fn phase_name(phase: ConstructionPhase) -> &'static str {
    match phase {
        ConstructionPhase::Schema => "Schema",
        ConstructionPhase::Inference => "Inference",
        ConstructionPhase::GraphArtifact => "Artifact",
        _ => "Other",
    }
}

fn requests(
    construction: &Graph<'_>,
    phase: ConstructionPhase,
) -> Vec<(ConstructionChargeSite, ConstructionCharge)> {
    construction
        .body()
        .charges()
        .recorded_requests()
        .iter()
        .filter(|(site, _)| site.phase == phase)
        .map(|(site, request)| match request {
            ConstructionChargeRequest::Units(units) => (*site, *units),
            ConstructionChargeRequest::CalculationOverflow { .. } => panic!("overflow at {site:?}"),
        })
        .collect()
}

fn total(requests: &[(ConstructionChargeSite, ConstructionCharge)]) -> ConstructionCharge {
    requests.iter().fold(charge(0, 0, 0, 0), |sum, (_, units)| {
        charge(
            sum.objects + units.objects,
            sum.text_bytes + units.text_bytes,
            sum.work + units.work,
            sum.shape_slots + units.shape_slots,
        )
    })
}

fn fmt(units: ConstructionCharge) -> String {
    format!(
        "({}, {}, {}, {})",
        units.objects, units.text_bytes, units.work, units.shape_slots
    )
}

fn schema_text(refusal: &OnnxSchemaBuildRefusal) -> String {
    match refusal {
        OnnxSchemaBuildRefusal::Schema(refusal) => {
            let node = refusal.node();
            match refusal.kind() {
                OnnxSchemaRefusalKind::AttributeNotAdmitted { op_type, attribute } => {
                    format!(
                        "Refused phase=Schema AttributeNotAdmitted node={node} op={op_type} attribute={attribute}"
                    )
                }
                other => format!("Refused phase=Schema {other:?}"),
            }
        }
        OnnxSchemaBuildRefusal::Association(refusal) => {
            format!("Refused phase=SourceAssociations {refusal:?}")
        }
    }
}

fn inference_text(refusal: &OnnxInferenceRefusal) -> String {
    use OnnxInferenceRefusal as R;
    let list = |list: &OnnxPortList| match list {
        OnnxPortList::Inputs => "input",
        OnnxPortList::Outputs => "output",
    };
    let body = match refusal {
        R::PortCount {
            list: OnnxPortList::Inputs,
            count,
        } => format!("PortCount inputs={count}"),
        R::PortCount {
            list: OnnxPortList::Outputs,
            count,
        } => format!("PortCount outputs={count}"),
        R::BindingValue { symbol } => format!("BindingValue symbol={symbol}"),
        R::BindingSymbol { symbol, truncated } => {
            format!(
                "BindingSymbol symbol={symbol}{}",
                if *truncated { "[truncated]" } else { "" }
            )
        }
        R::UnusedBinding { symbol } => format!("UnusedBinding symbol={symbol}"),
        R::InputType { input } => format!("InputType input={input}"),
        R::InputShapeAbsent { input } => format!("InputShapeAbsent input={input}"),
        R::InputRank { input } => format!("InputRank input={input}"),
        R::InputExtent { input, axis } => format!("InputExtent input={input} axis={axis}"),
        R::UnboundSymbol {
            input,
            axis,
            symbol,
        } => format!("UnboundSymbol input={input} axis={axis} symbol={symbol}"),
        R::UnknownExtent { input, axis } => format!("UnknownExtent input={input} axis={axis}"),
        R::PortTransport { list: l, port } => format!("PortTransport {}={port}", list(l)),
        R::ShapeOperandNotConstant {
            node,
            op_type,
            operand,
        } => format!("ShapeOperandNotConstant node={node} op={op_type} operand={operand}"),
        R::ElementType {
            node,
            op_type,
            operand,
        } => format!("ElementType node={node} op={op_type} operand={operand}"),
        R::OperandRank {
            node,
            op_type,
            operand,
        } => format!("OperandRank node={node} op={op_type} operand={operand}"),
        R::OperandExtent {
            node,
            op_type,
            operand,
        } => format!("OperandExtent node={node} op={op_type} operand={operand}"),
        R::OperandShape {
            node,
            op_type,
            operand,
        } => format!("OperandShape node={node} op={op_type} operand={operand}"),
        R::OperandValue {
            node,
            op_type,
            operand,
        } => format!("OperandValue node={node} op={op_type} operand={operand}"),
        R::AttributeShape {
            node,
            op_type,
            attribute,
        } => format!("AttributeShape node={node} op={op_type} attribute={attribute}"),
        R::ResultRank {
            node,
            op_type,
            result,
        } => format!("ResultRank node={node} op={op_type} result={result}"),
        R::ResultExtent {
            node,
            op_type,
            result,
        } => format!("ResultExtent node={node} op={op_type} result={result}"),
        R::NoComputation => "NoComputation nodes=0".to_owned(),
        R::DeclaredTypeConflict { value } => format!("DeclaredTypeConflict value={value}"),
        R::DeclaredShapeConflict { value } => format!("DeclaredShapeConflict value={value}"),
        R::OutputType { output } => format!("OutputType output={output}"),
        R::OutputRank { output } => format!("OutputRank output={output}"),
        R::OutputExtent { output, axis } => format!("OutputExtent output={output} axis={axis}"),
        R::WeightPayload { node } => format!("WeightPayload node={node}"),
        R::MaterializedBytes { node } => format!("MaterializedBytes node={node}"),
        R::ProducerFault { rule } => format!("ProducerFault rule={rule}"),
    };
    format!("Refused phase=Inference {body}")
}

fn artifact_text(refusal: &OnnxArtifactRefusal) -> String {
    match refusal {
        OnnxArtifactRefusal::ArtifactLimit { section } => {
            format!("Refused phase=Artifact ArtifactLimit section={section}")
        }
        OnnxArtifactRefusal::ArtifactBudget { category } => {
            format!("Refused phase=Artifact ArtifactLimit budget={category}")
        }
        other => format!("Refused phase=Artifact {other:?}"),
    }
}

fn outcome_text(construction: &Graph<'_>) -> String {
    match construction.cause() {
        None => "Ok".to_owned(),
        Some(ModelGraphCauseView::Builder(OnnxGraphBuildRefusal::Schema(refusal))) => {
            schema_text(refusal)
        }
        Some(ModelGraphCauseView::Builder(OnnxGraphBuildRefusal::Inference(refusal))) => {
            inference_text(refusal)
        }
        Some(ModelGraphCauseView::Builder(OnnxGraphBuildRefusal::Artifact(refusal))) => {
            artifact_text(refusal)
        }
        Some(other) => format!("Unexpected {other:?}"),
    }
}

fn hash_repr(hash: &tenta_core_types::ContentHash) -> ContentHashRepr {
    ContentHashRepr::of(hash).expect("hash repr")
}

fn port_repr(row: &OnnxGraphPortRow) -> GraphPortRepr {
    GraphPortRepr {
        struct_size: std::mem::size_of::<GraphPortRepr>(),
        role: row.role,
        pair: row.pair,
        dtype: row.dtype,
        rank: row.rank,
        min: row.min,
        max: row.max,
        symbol: row.symbol,
        value_dependent: row.value_dependent,
        reserved: 0,
    }
}

fn profile_repr(profile: &ProfileDescriptor) -> ProfileRefRepr {
    let mut name = [0_u8; 32];
    for (slot, byte) in name.iter_mut().zip(profile.name.as_bytes()) {
        *slot = *byte;
    }
    ProfileRefRepr {
        name,
        name_len: profile.name.len() as u32,
        version: profile.version,
        body_hash: hash_repr(&profile.body_hash),
        schema_ref: hash_repr(&profile.schema_ref),
    }
}

/// C14: the signature and the snapshot through `tenta-device`'s own functions.
fn signature_and_snapshot(
    artifact: &OnnxGraphArtifact<'_>,
    head: &OnnxGraphHead,
) -> (String, String) {
    let inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port_repr).collect();
    let outputs: Vec<GraphPortRepr> = head.outputs.iter().map(|(row, _)| port_repr(row)).collect();
    let signature = graph_signature_hash(&inputs, &outputs);
    assert_eq!(
        signature,
        hash_repr(artifact.signature()),
        "C14: the producer's signature"
    );
    let snapshot = graph_snapshot_hash(
        &hash_repr(artifact.identity()),
        artifact.head().len() as u64,
        &profile_repr(artifact.profile()),
        &signature,
    );
    (hex(&signature.digest), hex(&snapshot.digest))
}

/// The construction limits of a case: the defaults, except b54, whose 4,097 tensors pass B1's
/// default mapping budget before B3 can reach its weights cap (a raised B1 budget, like its raised
/// reader `tensors` limit; neither touches a B3 charge).
fn limits_of(name: &str) -> ConstructionCharge {
    if name.starts_with("b54") {
        charge(
            DEFAULT.objects * 10,
            DEFAULT.text_bytes,
            DEFAULT.work * 10,
            DEFAULT.shape_slots * 10,
        )
    } else {
        DEFAULT
    }
}

/// The lines the oracle writes for one case (`events` false for YuNet).
fn observed(
    name: &str,
    bytes: &[u8],
    bindings: Vec<(String, u64)>,
    events: bool,
) -> (Vec<String>, Option<Vec<u8>>) {
    let mut construction = construction(
        bytes,
        name,
        OnnxGraphBuilder::new(bindings),
        ModelLoadBudget::recording(limits_of(name)),
    );
    let _ = run(&mut construction);
    let mut lines = vec![format!("  outcome={}", outcome_text(&construction))];
    let schema = requests(&construction, ConstructionPhase::Schema);
    lines.push(format!(
        "  schema events={} charge={}",
        schema.len(),
        fmt(total(&schema))
    ));
    let refused_in_schema = matches!(
        construction.cause(),
        Some(ModelGraphCauseView::Builder(OnnxGraphBuildRefusal::Schema(
            _
        )))
    );
    if refused_in_schema {
        return (lines, None);
    }
    let inference = requests(&construction, ConstructionPhase::Inference);
    let artifact = requests(&construction, ConstructionPhase::GraphArtifact);
    let refused_in_inference = matches!(
        construction.cause(),
        Some(ModelGraphCauseView::Builder(
            OnnxGraphBuildRefusal::Inference(_)
        ))
    );
    lines.push(format!(
        "  inference events={} charge={}",
        inference.len(),
        fmt(total(&inference))
    ));
    let event_line = |(site, units): &(ConstructionChargeSite, ConstructionCharge)| {
        format!("    {:?} item={} {}", site.event, site.item, fmt(*units))
    };
    if refused_in_inference {
        if events {
            lines.extend(inference.iter().map(event_line));
        }
        return (lines, None);
    }
    lines.push(format!(
        "  artifact events={} charge={}",
        artifact.len(),
        fmt(total(&artifact))
    ));
    let ModelGraphOutcome::Complete(retained) = construction.into_outcome() else {
        return (lines, None);
    };
    let artifact_result = retained
        .construction()
        .result()
        .expect("the deposited artifact");
    if events {
        lines.extend(inference.iter().map(event_line));
        lines.extend(artifact.iter().map(event_line));
    }
    let head_bytes = artifact_result.head().to_vec();
    let profile = if SUPERSEDED_BY_VERSION_SIX.contains(&name) {
        tenta_model_runtime::weights::onnx_graph_profile_for(6).expect("profile")
    } else {
        onnx_graph_profile().expect("profile")
    };
    let (head, usage) = decode_onnx_graph_head(&head_bytes, &profile, &OnnxGraphParseLimits::FIXED)
        .unwrap_or_else(|error| panic!("{name}: C19: the head parses: {error:?}"));
    lines.push(format!(
        "  head bytes={} identity=tentaforge-onnx-graph/1 sha256={}",
        head_bytes.len(),
        hex(artifact_result.identity().digest())
    ));
    lines.push(format!(
        "  head file=heads/{name}.bin weights={} values={} nodes={} operations={} records={}",
        head.weight_count,
        head.values.len(),
        head.nodes.len(),
        head.operations.len(),
        head.records.len()
    ));
    let (signature, snapshot) = signature_and_snapshot(artifact_result, &head);
    lines.push(format!(
        "  signature tensor-graph-signature/1 sha256={signature}"
    ));
    lines.push(format!(
        "  snapshot tensor-graph-snapshot/1 sha256={snapshot}"
    ));
    lines.push(format!(
        "  manifest bytes={} sha256={}",
        head.manifest.len(),
        hex(&Sha256::digest(&head.manifest))
    ));
    lines.push(format!(
        "  parse charge=({}, {}, {}, {})",
        usage.objects, usage.text_bytes, usage.work, usage.shape_slots
    ));
    // C16: no value-dependent port, static dimensions only.
    for row in head
        .inputs
        .iter()
        .chain(head.outputs.iter().map(|(row, _)| row))
    {
        assert_eq!(row.value_dependent, 0, "{name}: C16");
    }
    assert!(head.values.iter().all(|v| {
        v.dimensions
            .iter()
            .all(|d| matches!(d, OnnxGraphDimension::Static(_)))
    }));
    // C18: the arena bytes are the source bytes; their leaves are the manifest's.
    let manifest =
        tenta_execution_artifact::ExecutionManifest::decode(&head.manifest).expect("manifest");
    assert_eq!(manifest.tensors.len(), artifact_result.weights().len());
    for (tensor, bytes) in manifest.tensors.iter().zip(artifact_result.weights()) {
        assert_eq!(tensor.chunks, chunk_leaves(bytes), "{name}: C18");
    }
    (lines, Some(head_bytes))
}

// ---- controls ---------------------------------------------------------------------------------

#[test]
fn the_s2_fixture_copy_is_byte_identical_to_the_packet() {
    verify_manifest("s2-onnx", S2_MANIFEST_SHA256, S2_FIXTURE_FILES);
}

fn corpus_files() -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir().join("corpus"))
        .expect("corpus")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "onnx"))
        .map(|path| {
            let name = path
                .file_stem()
                .expect("stem")
                .to_string_lossy()
                .into_owned();
            (name, std::fs::read(&path).expect("case"))
        })
        .collect();
    files.sort();
    files
}

/// C0: today's reader reads every S2 corpus file except the two named ones.
#[test]
fn c0_todays_reader_on_the_s2_corpus() {
    for (name, bytes) in corpus_files() {
        let read = read_model(
            &bytes,
            "model.onnx",
            &[],
            &mut budget(OnnxLimits::default().tensors),
        );
        match READER_REFUSED.iter().find(|(refused, _)| *refused == name) {
            Some((_, error)) => assert_eq!(
                format!("{:?}", read.expect_err("refused")),
                *error,
                "{name}"
            ),
            None => assert!(read.is_ok(), "{name}: {:?}", read.err()),
        }
    }
    let _ = OnnxError::Limit("tensors");
}

/// C2: the ten schema texts and the table hash equal the goldens; the profile names the grammar.
#[test]
fn c2_the_schema_table_and_profile_equal_the_goldens() {
    let text = goldens();
    // the goldens are the packet's: the entries of profile version 1
    for entry in ONNX_SCHEMA_TABLE.iter().filter(|entry| entry.profile == 1) {
        let digest = hex(&Sha256::digest(entry.canonical_text().as_bytes()));
        let line = format!(
            "schema ai.onnx/{}/{} onnx-schema/1 sha256={digest}",
            entry.op_type, entry.since
        );
        assert!(
            text.lines().any(|golden| golden.starts_with(&line)),
            "{line}"
        );
    }
    let profile = onnx_graph_profile().expect("profile");
    assert!(text.contains(&format!(
        "schema_ref onnx-schema-table/1 sha256={}",
        hex(profile.schema_ref.digest())
    )));
    assert!(text.contains(&format!(
        "body_hash onnx-graph-grammar/1 sha256={}",
        hex(profile.body_hash.digest())
    )));
}

/// Packet cases whose golden is a version 1 refusal that the wider Conv-11 of profile version 6 lifts (rank 3 and
/// dilated Convs). Their packet goldens are unchanged.
const SUPERSEDED_BY_VERSION_SIX: [&str; 1] = ["b04_conv_input_rank_3"];

/// **The Convs the first table refused build version 6 heads**: each superseded case completes the load and its head
/// parses under the version 6 profile.
#[test]
fn convs_the_first_table_refused_build_version_six_heads() {
    let bindings = bindings_of(&dir().join("corpus/specialisations.txt"));
    for (name, bytes) in corpus_files() {
        if !SUPERSEDED_BY_VERSION_SIX.contains(&name.as_str()) {
            continue;
        }
        let (_, head) = observed(
            &name,
            &bytes,
            bindings.get(&name).cloned().unwrap_or_default(),
            true,
        );
        assert!(head.is_some(), "{name}: builds a head");
    }
}

/// C3, C4, C5, C14, C16, C17, C18, C19 on the S2 corpus: every case's outcome, events, charges and
/// head lines equal its golden block; accepted heads equal the golden bytes.
#[test]
fn c3_c4_c5_every_s2_corpus_case_meets_its_golden() {
    // (the list of superseded cases is the constant below)
    let blocks = blocks();
    let bindings = bindings_of(&dir().join("corpus/specialisations.txt"));
    let mut checked = 0;
    for (name, bytes) in corpus_files() {
        if name == "b41_input_shape_absent" {
            continue; // the reader refuses it first (C0)
        }
        // The packet's goldens for these are version 1 refusals that the wider Conv-11 (profile version 6) lifts;
        // `convs_the_first_table_refused_build_version_six_heads` holds them. The goldens file is unchanged.
        if SUPERSEDED_BY_VERSION_SIX.contains(&name.as_str()) {
            continue;
        }
        let (lines, head) = observed(
            &name,
            &bytes,
            bindings.get(&name).cloned().unwrap_or_default(),
            true,
        );
        let golden = blocks
            .get(&name)
            .unwrap_or_else(|| panic!("{name}: golden block"));
        assert_eq!(&lines, golden, "{name}");
        if let Some(head) = head {
            let golden_head = std::fs::read(dir().join("heads").join(format!("{name}.bin")))
                .expect("golden head");
            assert_eq!(head, golden_head, "{name}: C3 head bytes");
        }
        checked += 1;
    }
    assert_eq!(checked + SUPERSEDED_BY_VERSION_SIX.len(), 78);
}

/// C3 on the S1 positive corpus (ADR-0046 §8: artifact goldens for the S1 corpus graphs).
#[test]
fn c3_every_s1_positive_case_meets_its_golden() {
    let blocks = blocks();
    let mut files: Vec<PathBuf> = std::fs::read_dir(fixture_dir("s1-onnx"))
        .expect("s1 corpus")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| {
            path.extension().is_some_and(|ext| ext == "onnx")
                && path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with('p'))
        })
        .collect();
    files.sort();
    assert_eq!(files.len(), 19);
    for path in files {
        let name = path
            .file_stem()
            .expect("stem")
            .to_string_lossy()
            .into_owned();
        let bytes = std::fs::read(&path).expect("case");
        let (lines, head) = observed(&name, &bytes, Vec::new(), true);
        assert_eq!(&lines, blocks.get(&name).expect("golden"), "{name}");
        let golden_head =
            std::fs::read(dir().join("heads").join(format!("{name}.bin"))).expect("golden head");
        assert_eq!(head.expect("a head"), golden_head, "{name}");
    }
}

/// YuNet, vendored in the repository since TF-P02-080 S3 (decision S3-8), so its controls run in
/// the default gate; an absent or different file fails loudly instead of skipping (review L-7).
fn yunet() -> Vec<u8> {
    let bytes = std::fs::read(YUNET_PATH)
        .unwrap_or_else(|error| panic!("YuNet is required at {YUNET_PATH}: {error}"));
    assert_eq!(
        hex(&Sha256::digest(&bytes)),
        YUNET_SHA256,
        "YuNet at {YUNET_PATH}"
    );
    bytes
}

/// C5 on YuNet: the block and the per-event summary equal the goldens; the head equals the golden.
#[test]
fn c5_yunet_whole_document() {
    let bytes = yunet();
    let blocks = blocks();
    let golden = blocks.get("yunet").expect("yunet block");
    let (lines, head) = observed("yunet", &bytes, Vec::new(), false);
    let golden_block: Vec<String> = golden
        .iter()
        .filter(|line| !line.starts_with("  yunet "))
        .cloned()
        .collect();
    assert_eq!(lines, golden_block);
    let golden_head = std::fs::read(dir().join("heads/yunet.bin")).expect("yunet head");
    assert_eq!(head.expect("a head"), golden_head);
    // the per-event summary
    let mut construction = construction(
        &bytes,
        "yunet",
        OnnxGraphBuilder::new(Vec::new()),
        ModelLoadBudget::recording(DEFAULT),
    );
    run(&mut construction).expect("YuNet builds");
    let mut summary: BTreeMap<(String, String), (usize, ConstructionCharge)> = BTreeMap::new();
    for phase in [
        ConstructionPhase::Inference,
        ConstructionPhase::GraphArtifact,
    ] {
        for (site, units) in requests(&construction, phase) {
            let entry = summary
                .entry((phase_name(phase).to_owned(), format!("{:?}", site.event)))
                .or_insert((0, charge(0, 0, 0, 0)));
            entry.0 += 1;
            entry.1 = total(&[(site, entry.1), (site, units)]);
        }
    }
    let observed: Vec<String> = summary
        .iter()
        .map(|((phase, kind), (count, units))| {
            format!(
                "  yunet {phase} {kind} count={count} charge={}",
                fmt(*units)
            )
        })
        .collect();
    let golden_summary: Vec<String> = golden
        .iter()
        .filter(|line| line.starts_with("  yunet "))
        .cloned()
        .collect();
    assert_eq!(observed, golden_summary);
}

/// C6: a work limit of total − 1 refuses at the last event with `Budget { phase }`; the exact
/// total passes (a01, last event IdentifyArtifact; b33's FoldOperand in phase Inference).
#[test]
fn c6_charge_frontiers() {
    for (name, phase) in [
        ("a01_conv_relu_maxpool", ConstructionPhase::GraphArtifact),
        (
            "b33_second_node_value_dependent",
            ConstructionPhase::Inference,
        ),
    ] {
        let bytes = std::fs::read(dir().join("corpus").join(format!("{name}.onnx"))).expect("case");
        let mut probe = construction(
            &bytes,
            name,
            OnnxGraphBuilder::new(Vec::new()),
            ModelLoadBudget::new(DEFAULT),
        );
        let _ = run(&mut probe);
        let used = probe.body().charges().usage();
        let exact = charge(
            DEFAULT.objects,
            DEFAULT.text_bytes,
            used.work,
            DEFAULT.shape_slots,
        );
        let mut at_exact = construction(
            &bytes,
            name,
            OnnxGraphBuilder::new(Vec::new()),
            ModelLoadBudget::new(exact),
        );
        let reply = run(&mut at_exact);
        if phase == ConstructionPhase::GraphArtifact {
            assert_eq!(reply, Ok(()));
        } else {
            assert_eq!(reply, Err(ModelLoadInterrupted::Builder { phase }));
        }
        let short = charge(
            DEFAULT.objects,
            DEFAULT.text_bytes,
            used.work - 1,
            DEFAULT.shape_slots,
        );
        let mut below = construction(
            &bytes,
            name,
            OnnxGraphBuilder::new(Vec::new()),
            ModelLoadBudget::new(short),
        );
        assert_eq!(
            run(&mut below),
            Err(ModelLoadInterrupted::Budget { phase }),
            "{name}"
        );
    }
}

/// C7: b33 is refused at node 1: Interrupted, node 0's inference retained, node 1's refusal first.
#[test]
fn c7_custody_after_a_refusal() {
    let bytes =
        std::fs::read(dir().join("corpus/b33_second_node_value_dependent.onnx")).expect("case");
    let mut construction = construction(
        &bytes,
        "b33",
        OnnxGraphBuilder::new(Vec::new()),
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        run(&mut construction),
        Err(ModelLoadInterrupted::Builder {
            phase: ConstructionPhase::Inference
        })
    );
    let ModelGraphOutcome::Interrupted(retained) = construction.into_outcome() else {
        panic!("Interrupted");
    };
    let construction = retained.construction();
    let partial = construction.partial();
    assert_eq!(
        partial.inference().nodes(),
        &[OnnxInferredNode::Inferred {
            node: 0,
            dtype: 66,
            shape: vec![1, 4, 8, 8],
            fields: Vec::new(),
        }]
    );
    assert_eq!(
        partial
            .schema_result()
            .map(|graph| graph.schema().nodes().len()),
        Some(2),
        "the B2 records are retained"
    );
    assert!(partial.artifact().head_bytes().is_none());
    match construction.cause() {
        Some(ModelGraphCauseView::Builder(OnnxGraphBuildRefusal::Inference(refusal))) => {
            assert_eq!(
                refusal,
                &OnnxInferenceRefusal::ShapeOperandNotConstant {
                    node: 1,
                    op_type: "Reshape".to_owned(),
                    operand: "shape"
                }
            )
        }
        other => panic!("node 1's refusal, found {other:?}"),
    }
}

/// C8: a panic at `(GraphArtifact, EncodeSection, item 5)`: the panic slot holds the payload, the
/// partial head holds exactly sections 1–4 (equal to the golden head's prefix), no identity.
#[test]
fn c8_custody_after_a_panic_in_the_artifact_phase() {
    let name = "a01_conv_relu_maxpool";
    let bytes = std::fs::read(dir().join("corpus").join(format!("{name}.onnx"))).expect("case");
    let at = ConstructionChargeSite::new(
        ConstructionPhase::GraphArtifact,
        ConstructionChargeEvent::EncodeSection,
        5,
    );
    let mut construction = construction(
        &bytes,
        name,
        OnnxGraphBuilder::new(Vec::new()),
        ModelLoadBudget::panicking_at(DEFAULT, at, 1, 0x52),
    );
    assert_eq!(
        run(&mut construction),
        Err(ModelLoadInterrupted::Panic {
            phase: ConstructionPhase::Build
        })
    );
    let raised = construction.body().charges().raised_payload_address();
    match construction.cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Panic(payload))) => {
            assert_eq!(Some(payload.address()), raised)
        }
        other => panic!("the raw payload, found {other:?}"),
    }
    let partial = construction.partial().artifact();
    assert_eq!(partial.sections(), 4);
    let written = partial.head_bytes().expect("the partial head");
    let golden = std::fs::read(dir().join("heads").join(format!("{name}.bin"))).expect("golden");
    assert_eq!(written, &golden[..written.len()]);
    assert!(matches!(
        construction.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
}

/// C9: a budget refusal at `HashWeight` item 1 of a01: the partial head holds sections 1–8 equal to
/// the golden prefix and the leaves hashed so far; nothing gives it an identity.
#[test]
fn c9_custody_of_a_partly_built_head() {
    let bytes = std::fs::read(dir().join("corpus/a01_conv_relu_maxpool.onnx")).expect("a01");
    c9_at("a01_conv_relu_maxpool", &bytes, 1);
}

/// C9 on YuNet, at `HashWeight` item 50.
#[test]
fn c9_yunet_custody_of_a_partly_built_head() {
    c9_at("yunet", &yunet(), 50);
}

fn c9_at(name: &str, bytes: &[u8], item: u64) {
    let (name, bytes) = (name.to_owned(), bytes.to_vec());
    {
        let mut probe = construction(
            &bytes,
            &name,
            OnnxGraphBuilder::new(Vec::new()),
            ModelLoadBudget::recording(DEFAULT),
        );
        run(&mut probe).expect("builds");
        let requests = probe.body().charges().recorded_requests();
        let stop = requests
            .iter()
            .position(|(site, _)| {
                site.phase == ConstructionPhase::GraphArtifact
                    && site.event == ConstructionChargeEvent::HashWeight
                    && site.item == item
            })
            .expect("the HashWeight event");
        let work: u64 = requests[..=stop]
            .iter()
            .map(|(_, request)| match request {
                ConstructionChargeRequest::Units(units) => units.work,
                ConstructionChargeRequest::CalculationOverflow { .. } => 0,
            })
            .sum();
        let limits = charge(
            DEFAULT.objects,
            DEFAULT.text_bytes,
            work - 1,
            DEFAULT.shape_slots,
        );
        let mut construction = construction(
            &bytes,
            &name,
            OnnxGraphBuilder::new(Vec::new()),
            ModelLoadBudget::new(limits),
        );
        assert_eq!(
            run(&mut construction),
            Err(ModelLoadInterrupted::Budget {
                phase: ConstructionPhase::GraphArtifact
            })
        );
        let partial = construction.partial().artifact();
        assert_eq!(partial.sections(), 8, "{name}");
        let written = partial.head_bytes().expect("the partial head");
        let golden =
            std::fs::read(dir().join("heads").join(format!("{name}.bin"))).expect("golden");
        assert_eq!(written, &golden[..written.len()], "{name}");
        assert_eq!(partial.leaves().len() as u64, item, "{name}");
        assert!(matches!(
            construction.into_outcome(),
            ModelGraphOutcome::Interrupted(_)
        ));
    }
}

/// C15: producing a head twice gives identical bytes and charges.
#[test]
fn c15_determinism() {
    let bytes = std::fs::read(dir().join("corpus/a01_conv_relu_maxpool.onnx")).expect("a01");
    let first = observed("a01_conv_relu_maxpool", &bytes, Vec::new(), true);
    let second = observed("a01_conv_relu_maxpool", &bytes, Vec::new(), true);
    assert_eq!(first, second);
}

/// C15 on YuNet.
#[test]
fn c15_yunet_determinism() {
    let bytes = yunet();
    assert_eq!(
        observed("yunet", &bytes, Vec::new(), true),
        observed("yunet", &bytes, Vec::new(), true)
    );
}

/// C19: a lowered parse limit makes `CheckHead` refuse with `ArtifactLimit { budget }` and leaves
/// a ten-section builder without identity.
#[test]
fn c19_checkhead_holds_the_producer_to_the_parse_budget() {
    let bytes = std::fs::read(dir().join("corpus/a01_conv_relu_maxpool.onnx")).expect("a01");
    let limits = OnnxGraphParseLimits {
        work: 10,
        ..OnnxGraphParseLimits::FIXED
    };
    let builder = OnnxGraphBuilder::new(Vec::new()).with_parse_limits(limits);
    let mut construction = construction(&bytes, "a01", builder, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run(&mut construction),
        Err(ModelLoadInterrupted::Builder {
            phase: ConstructionPhase::GraphArtifact
        })
    );
    match construction.cause() {
        Some(ModelGraphCauseView::Builder(OnnxGraphBuildRefusal::Artifact(
            OnnxArtifactRefusal::ArtifactBudget { category },
        ))) => {
            assert_eq!(*category, "work");
        }
        other => panic!("ArtifactBudget, found {other:?}"),
    }
    assert_eq!(construction.partial().artifact().sections(), 10);
    assert!(
        construction.result().is_none(),
        "complete, but never deposited"
    );
    assert!(matches!(
        construction.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
}

/// C21: the 600 seeded random graphs of the oracle's generator: every outcome is a typed refusal
/// or a head `CheckHead` accepted, and the outcome lines hash to the golden digest.
#[test]
fn c21_random_graphs_never_reach_a_producer_fault() {
    let c21 = dir().join("c21");
    let bindings = bindings_of(&c21.join("specialisations.txt"));
    let mut lines = Vec::new();
    let mut histogram: BTreeMap<String, usize> = BTreeMap::new();
    for case in 0..600 {
        let name = format!("c21_{case:03}");
        let bytes = std::fs::read(c21.join(format!("{name}.onnx"))).expect("c21 graph");
        let mut construction = construction(
            &bytes,
            &name,
            OnnxGraphBuilder::new(bindings.get(&name).cloned().unwrap_or_default()),
            ModelLoadBudget::new(DEFAULT),
        );
        let _ = run(&mut construction);
        let outcome = outcome_text(&construction);
        assert!(
            !outcome.contains("ProducerFault") && !outcome.contains("Unexpected"),
            "{name}: {outcome}"
        );
        let key = if outcome == "Ok" {
            "Ok".to_owned()
        } else {
            outcome.split(' ').nth(2).expect("kind").to_owned()
        };
        *histogram.entry(key).or_default() += 1;
        lines.push(format!("{case} {outcome}"));
    }
    let digest = hex(&Sha256::digest(lines.join("\n").as_bytes()));
    let text = goldens();
    assert!(
        text.contains(&format!("c21 outcomes sha256={digest}")),
        "C21 digest {digest}"
    );
    for (kind, count) in histogram {
        assert!(
            text.contains(&format!("c21 {kind} {count}")),
            "c21 {kind} {count}"
        );
    }
}

// ---- review M-2: rules with no killing control in the corpus ---------------------------------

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

fn field(number: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = varint(number << 3 | 2);
    out.extend(varint(payload.len() as u64));
    out.extend_from_slice(payload);
    out
}

fn scalar(number: u64, value: u64) -> Vec<u8> {
    let mut out = varint(number << 3);
    out.extend(varint(value));
    out
}

/// A float `ValueInfoProto` whose dims are values or symbols.
fn info(name: &str, dims: &[&str]) -> Vec<u8> {
    let shape: Vec<u8> = dims
        .iter()
        .flat_map(|dim| match dim.parse::<u64>() {
            Ok(value) => field(1, &scalar(1, value)),
            Err(_) => field(1, &field(2, dim.as_bytes())),
        })
        .collect();
    let tensor_type = [scalar(1, 1), field(2, &shape)].concat();
    [field(1, name.as_bytes()), field(2, &field(1, &tensor_type))].concat()
}

/// A one-node model: `op(x) -> y`, IR 6, `ai.onnx` 11.
fn one_node(op: &str, x: &[&str], y: &[&str]) -> Vec<u8> {
    let node = [
        field(1, b"x"),
        field(2, b"y"),
        field(3, b"n0"),
        field(4, op.as_bytes()),
    ]
    .concat();
    let graph = [
        field(1, &node),
        field(2, b"g"),
        field(11, &info("x", x)),
        field(12, &info("y", y)),
    ]
    .concat();
    let opset = [field(1, b""), scalar(2, 11)].concat();
    [scalar(1, 6), field(8, &opset), field(7, &graph)].concat()
}

/// `CheckDeclared` compares a bound `dim_param` (contract §3.5): Transpose of `x[N,4,8,8]` with
/// `N = 1` is `[8,8,4,1]`, and an output declared `[N,8,4,1]` conflicts on axis 0 (review R1).
#[test]
fn checkdeclared_compares_a_bound_symbol() {
    let bytes = one_node("Transpose", &["N", "4", "8", "8"], &["N", "8", "4", "1"]);
    let mut construction = construction(
        &bytes,
        "bound",
        OnnxGraphBuilder::new(vec![("N".to_owned(), 1)]),
        ModelLoadBudget::new(DEFAULT),
    );
    let _ = run(&mut construction);
    assert_eq!(
        outcome_text(&construction),
        "Refused phase=Inference DeclaredShapeConflict value=y"
    );
}

/// The specialisation is recorded sorted by symbol bytes (contract §2): bindings given as `N, M`
/// are written `M, N`, and the head parses (review R2).
#[test]
fn bindings_are_recorded_sorted() {
    let bytes = one_node("Relu", &["N", "M", "8", "8"], &["N", "M", "8", "8"]);
    let mut construction = construction(
        &bytes,
        "two-bindings",
        OnnxGraphBuilder::new(vec![("N".to_owned(), 1), ("M".to_owned(), 4)]),
        ModelLoadBudget::new(DEFAULT),
    );
    run(&mut construction).expect("builds");
    let artifact = construction.result().expect("the head");
    let profile = onnx_graph_profile().expect("profile");
    let (head, _) = decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
        .expect("parses");
    assert_eq!(
        head.specialisation,
        vec![("M".to_owned(), 4), ("N".to_owned(), 1)]
    );
    assert_eq!(head.inputs[0].max[..4], [1, 4, 8, 8]);
}

/// C20's S2 half: the producer refuses a head past the cap with `ArtifactLimit` at the section
/// that crosses it, and a cap equal to the head passes (review R9; the two-mode load is S3's).
#[test]
fn c20_the_producer_refuses_a_head_past_the_cap() {
    let name = "a01_conv_relu_maxpool";
    let bytes = std::fs::read(dir().join("corpus").join(format!("{name}.onnx"))).expect("a01");
    let golden = std::fs::read(dir().join("heads").join(format!("{name}.bin"))).expect("golden");
    let length = golden.len() as u64;
    let mut at_cap = construction(
        &bytes,
        name,
        OnnxGraphBuilder::new(Vec::new()).with_head_cap(length),
        ModelLoadBudget::new(DEFAULT),
    );
    run(&mut at_cap).expect("a head of exactly the cap");
    let mut past = construction(
        &bytes,
        name,
        OnnxGraphBuilder::new(Vec::new()).with_head_cap(length - 1),
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        run(&mut past),
        Err(ModelLoadInterrupted::Builder {
            phase: ConstructionPhase::GraphArtifact
        })
    );
    assert_eq!(
        outcome_text(&past),
        "Refused phase=Artifact ArtifactLimit section=10"
    );
    assert_eq!(past.partial().artifact().sections(), 9);
}
