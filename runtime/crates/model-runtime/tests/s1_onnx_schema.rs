// =============================================================================
// File: s1_onnx_schema.rs
// Description: TF-P02-080 slice S1 (B2 for YuNet's eight operators) on the accepted packet's corpus:
//              controls C1-C13 of corpus.md, each outcome, normalized record, declared shape and
//              charge asserted against the oracle's independent goldens.
// Example: cargo test -p tenta-model-runtime --features fixture --test s1_onnx_schema
// =============================================================================
#![cfg(feature = "fixture")]

//! The fixtures under `tests/fixtures/s1-onnx/` are byte copies of the accepted packet
//! (`evidence/TF-P02-080/s1-yunet-b2-readiness-20261004/`: `corpus/`, `goldens/`, and the card's
//! `schema-resolution-20261004.txt`), pinned by their `MANIFEST.sha256`. No test reads `evidence/`.
//! YuNet is not copied (packet decision): its controls read it in place at its pinned SHA-256 and
//! skip with a named reason when it is absent.

mod b1_support;

use b1_support::{charge, fixture_dir, verify_manifest};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionChargeEvent, ConstructionChargeRefusal,
    ConstructionChargeRequest, ConstructionChargeSite, ConstructionCharges, ConstructionPhase,
};
use tenta_ir::IrRegistry;
use tenta_ir::onnx_schema::{
    ONNX_SCHEMA_TABLE, OnnxAutoPad, OnnxChoice, OnnxCoordinateTransformation, OnnxNearestMode,
    OnnxNormalizedValue, OnnxOperandRefusal, OnnxPadMode, OnnxResizeMode, OnnxRuleConstant,
    OnnxSchemaEntry, declared_output_shape, operator_versions, select_version,
};
use tenta_model_formats::onnx::{
    Dimension, ModelBudget, ModelDocument, OnnxBudget, OnnxError, OnnxGraphLimits, OnnxLimits,
    Payload, ProtoLimits, TypeBody, read_model,
};
use tenta_model_runtime::{
    ArtifactStage, CanonicalTensorMapping, CanonicalTensorName, ComponentId, ComponentKind,
    LoadProtocolViolation, ManifestStage, MappedStage, ModelComponentRef, ModelGraphCauseView,
    ModelGraphConstruction, ModelGraphOutcome, ModelLoadBody, ModelLoadBudget, ModelLoadCauseView,
    ModelLoadInterrupted, ModelLoadPurpose, ModelMappingInput, ModelRuntimeRefusal,
    OnnxAssociationBuilder, OnnxAssociationPartial, OnnxSchemaBuildPartial, OnnxSchemaBuildRefusal,
    OnnxSchemaBuilder, OnnxSchemaRefusal, OnnxSchemaRefusalKind, OnnxSourceConstruction,
    OnnxWeightSource, RegistryStage, TensorRegistry, WeightArtifactSource,
};
use tenta_quant::{RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion};

/// SHA-256 of `tests/fixtures/s1-onnx/MANIFEST.sha256`.
const S1_MANIFEST_SHA256: &str = "227abefd15094045a58e79b1f0edfb17e1e4d43b4573a7d6a6344a6a96306a50";
/// 53 corpus files, the reader precondition, the two goldens and the resolution table.
const S1_FIXTURE_FILES: usize = 57;

const DEFAULT: ConstructionCharge = ConstructionBudget::DEFAULT_LIMITS;

/// YuNet, read in place (packet corpus.md section 1).
fn yunet_path_file() -> &'static str {
    tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx")
}
const YUNET_SHA256: &str = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4";

fn dir() -> PathBuf {
    fixture_dir("s1-onnx")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
}

fn budget() -> ModelBudget {
    ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).expect("budget"),
        OnnxGraphLimits::default(),
    )
}

fn document(bytes: &[u8]) -> ModelDocument<'_> {
    read_model(bytes, "model.onnx", &[], &mut budget()).expect("the reader admits it")
}

fn converted(bytes: &[u8]) -> OnnxSourceConstruction<'_> {
    let mut construction = OnnxSourceConstruction::holding(document(bytes));
    OnnxWeightSource::of(&mut construction).expect("the converter admits it");
    construction
}

fn component(source: &OnnxSourceConstruction<'_>) -> ModelComponentRef {
    let source = source.completed().expect("a completed source");
    ModelComponentRef::new(
        ComponentId::parse("s1-onnx", 1).expect("component id"),
        ComponentKind::Target,
        source.artifact_hash().clone(),
        1,
        source.format().clone(),
    )
}

/// The explicit mapping `t{j}` → the registry's j-th name, as B1's frozen inputs build it.
fn mapping(bytes: &[u8]) -> CanonicalTensorMapping {
    let mut body = ModelLoadBody::prepare(
        converted(bytes),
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
    for (index, name) in names.iter().enumerate() {
        mapping
            .map(
                CanonicalTensorName::new(&format!("t{index}")).expect("canonical"),
                name,
            )
            .expect("mapping entry");
    }
    mapping
}

type Schema<'s> = ModelGraphConstruction<OnnxSchemaBuilder<'s>>;

fn schema_construction(bytes: &[u8], lender: ModelLoadBudget) -> Schema<'_> {
    let source = converted(bytes);
    let component = component(&source);
    ModelGraphConstruction::prepare(
        source,
        component,
        ModelMappingInput::Explicit(mapping(bytes)),
        Vec::new(),
        OnnxSchemaBuilder::new(),
        OnnxSchemaBuildPartial::new(),
        lender,
    )
}

/// The common phases, then the build stage; returns the build stage's reply.
fn run(construction: &mut Schema<'_>) -> Result<(), ModelLoadInterrupted> {
    ArtifactStage::of(construction.stage_body())
        .and_then(ArtifactStage::bind)
        .and_then(ManifestStage::registry)
        .and_then(RegistryStage::map)
        .expect("the common phases return");
    MappedStage::build(construction)
}

/// The usage of the same load with the B1 association builder only.
fn association_only_usage(bytes: &[u8]) -> ConstructionCharge {
    let source = converted(bytes);
    let component = component(&source);
    let mut construction = ModelGraphConstruction::prepare(
        source,
        component,
        ModelMappingInput::Explicit(mapping(bytes)),
        Vec::new(),
        OnnxAssociationBuilder::new(),
        OnnxAssociationPartial::new(),
        ModelLoadBudget::new(DEFAULT),
    );
    ArtifactStage::of(construction.stage_body())
        .and_then(ArtifactStage::bind)
        .and_then(ManifestStage::registry)
        .and_then(RegistryStage::map)
        .expect("the common phases return");
    MappedStage::build(&mut construction).expect("B1 associations complete");
    construction.body().charges().usage()
}

/// The `Schema`-phase requests a recording lender received.
fn schema_requests(construction: &Schema<'_>) -> Vec<(ConstructionChargeSite, ConstructionCharge)> {
    construction
        .body()
        .charges()
        .recorded_requests()
        .iter()
        .filter(|(site, _)| site.phase == ConstructionPhase::Schema)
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

// =================================================================================================
// The goldens
// =================================================================================================

#[derive(Debug, Default)]
struct CaseGolden {
    outcome: String,
    events: usize,
    totals: ConstructionCharge,
    checked: usize,
    mismatched: usize,
    nodes: Vec<String>,
    resolved_before: Option<usize>,
}

#[derive(Debug, Default)]
struct Goldens {
    versions: BTreeMap<String, String>,
    schemas: BTreeMap<String, (String, String)>,
    cases: BTreeMap<String, CaseGolden>,
    yunet: CaseGolden,
    yunet_kinds: BTreeMap<String, (usize, ConstructionCharge)>,
}

fn fields(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .filter_map(|word| word.split_once('='))
        .collect()
}

fn number(fields: &BTreeMap<&str, &str>, key: &str) -> u64 {
    fields
        .get(key)
        .unwrap_or_else(|| panic!("field {key}"))
        .parse()
        .expect("number")
}

fn totals_of(fields: &BTreeMap<&str, &str>) -> ConstructionCharge {
    charge(
        number(fields, "objects"),
        number(fields, "text"),
        number(fields, "work"),
        number(fields, "shape"),
    )
}

impl Goldens {
    fn load() -> Self {
        let text = std::fs::read_to_string(dir().join("s1-goldens.txt")).expect("goldens");
        let mut goldens = Self::default();
        let mut schema: Option<(String, String, String)> = None;
        let mut case: Option<String> = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("versions ") {
                let mut words = rest.split_whitespace();
                let op = words.next().expect("op").to_owned();
                let list = words.next().expect("list").to_owned();
                assert_eq!(words.next(), Some("equal"), "Operators.md cross-check");
                goldens.versions.insert(op, list);
            } else if let Some(rest) = line.strip_prefix("schema ") {
                if let Some((key, digest, text)) = schema.take() {
                    goldens.schemas.insert(key, (digest, text));
                }
                let key = rest.split_whitespace().next().expect("key").to_owned();
                let digest = rest.split_once("sha256=").expect("sha").1.to_owned();
                schema = Some((key, digest, String::new()));
            } else if let Some(rest) = line.strip_prefix("  | ") {
                let (_, _, text) = schema.as_mut().expect("schema block");
                text.push_str(rest);
                text.push('\n');
            } else if line.starts_with("## corpus") {
                if let Some((key, digest, text)) = schema.take() {
                    goldens.schemas.insert(key, (digest, text));
                }
            } else if line.starts_with("#") {
            } else if !line.starts_with(' ') {
                let name = line.split_whitespace().next().expect("case").to_owned();
                let outcome = line.split_once("outcome=").expect("outcome").1.to_owned();
                let golden = CaseGolden {
                    outcome,
                    ..CaseGolden::default()
                };
                if name == "yunet" {
                    goldens.yunet = golden;
                } else {
                    goldens.cases.insert(name.clone(), golden);
                }
                case = Some(name);
            } else {
                let name = case.as_ref().expect("a case");
                let golden = if name == "yunet" {
                    &mut goldens.yunet
                } else {
                    goldens.cases.get_mut(name).expect("case")
                };
                let trimmed = line.trim_start();
                if let Some(rest) = trimmed.strip_prefix("charge ") {
                    let fields = fields(rest);
                    golden.events = number(&fields, "events") as usize;
                    golden.totals = totals_of(&fields);
                } else if let Some(rest) = trimmed.strip_prefix("declared shapes ") {
                    let fields = fields(rest);
                    golden.checked = number(&fields, "checked") as usize;
                    golden.mismatched = number(&fields, "mismatched") as usize;
                } else if trimmed.starts_with("node ") {
                    golden.nodes.push(trimmed.to_owned());
                } else if let Some(rest) = trimmed.strip_prefix("resolved before the refusal: ") {
                    golden.resolved_before = Some(
                        rest.split_whitespace()
                            .next()
                            .expect("n")
                            .parse()
                            .expect("n"),
                    );
                } else if let Some(rest) = trimmed.strip_prefix("yunet events ") {
                    let kind = rest.split_whitespace().next().expect("kind").to_owned();
                    let fields = fields(rest);
                    goldens.yunet_kinds.insert(
                        kind,
                        (number(&fields, "count") as usize, totals_of(&fields)),
                    );
                } else {
                    panic!("unparsed golden line {line:?}");
                }
            }
        }
        goldens
    }
}

// =================================================================================================
// Rendering the implementation's answers in the oracle's notation
// =================================================================================================

fn refusal_text(refusal: &OnnxSchemaRefusal) -> String {
    let node = refusal.node();
    let operands = |refusal: &OnnxOperandRefusal| match refusal {
        OnnxOperandRefusal::TooMany {
            positions,
            non_empty,
            max,
        } => format!("positions={positions} non_empty={non_empty} max={max}"),
        OnnxOperandRefusal::MissingRequired {
            positions,
            non_empty,
            position,
        } => format!("positions={positions} non_empty={non_empty} missing_position={position}"),
    };
    let body = match refusal.kind() {
        OnnxSchemaRefusalKind::MissingImport { ir } => format!("MissingImport node={node} ir={ir}"),
        OnnxSchemaRefusalKind::UnregisteredDomain { domain, op_type } => {
            format!("UnregisteredDomain node={node} domain={domain} op={op_type}")
        }
        OnnxSchemaRefusalKind::ImportOutOfRange { import, max } => {
            format!("ImportOutOfRange node={node} import={import} max={max}")
        }
        OnnxSchemaRefusalKind::UnregisteredOperator { op_type } => {
            format!("UnregisteredOperator node={node} op={op_type}")
        }
        OnnxSchemaRefusalKind::NoVersionAtImport { op_type, import } => {
            format!("NoVersionAtImport node={node} op={op_type} import={import}")
        }
        OnnxSchemaRefusalKind::UnregisteredVersion {
            op_type,
            since,
            import,
        } => format!("UnregisteredVersion node={node} op={op_type} since={since} import={import}"),
        OnnxSchemaRefusalKind::InputArity { op_type, refusal } => {
            format!("InputArity node={node} op={op_type} {}", operands(refusal))
        }
        OnnxSchemaRefusalKind::OutputArity { op_type, refusal } => {
            format!("OutputArity node={node} op={op_type} {}", operands(refusal))
        }
        OnnxSchemaRefusalKind::UnknownAttribute { op_type, attribute }
        | OnnxSchemaRefusalKind::AttributeType { op_type, attribute }
        | OnnxSchemaRefusalKind::MissingRequiredAttribute { op_type, attribute }
        | OnnxSchemaRefusalKind::AttributeValue { op_type, attribute }
        | OnnxSchemaRefusalKind::AttributeNotAdmitted { op_type, attribute }
        | OnnxSchemaRefusalKind::MaterializedBytes { op_type, attribute } => {
            let kind = format!("{:?}", refusal.kind());
            let kind = kind.split([' ', '{']).next().unwrap_or_default().to_owned();
            format!("{kind} node={node} op={op_type} attribute={attribute}")
        }
        OnnxSchemaRefusalKind::InputNotAdmitted { op_type, input } => {
            format!("InputNotAdmitted node={node} op={op_type} input={input}")
        }
        OnnxSchemaRefusalKind::OutputNotAdmitted { op_type, output } => {
            format!("OutputNotAdmitted node={node} op={op_type} output={output}")
        }
        OnnxSchemaRefusalKind::AttributeAllocation {
            op_type, attribute, ..
        } => format!("AttributeAllocation node={node} op={op_type} attribute={attribute}"),
    };
    format!("Refused {body}")
}

fn choice_text(choice: OnnxChoice) -> &'static str {
    match choice {
        OnnxChoice::AutoPad(OnnxAutoPad::NotSet) => "NOTSET",
        OnnxChoice::AutoPad(OnnxAutoPad::SameUpper) => "SAME_UPPER",
        OnnxChoice::AutoPad(OnnxAutoPad::SameLower) => "SAME_LOWER",
        OnnxChoice::AutoPad(OnnxAutoPad::Valid) => "VALID",
        OnnxChoice::ResizeMode(OnnxResizeMode::Nearest) => "nearest",
        OnnxChoice::ResizeMode(OnnxResizeMode::Linear) => "linear",
        OnnxChoice::ResizeMode(OnnxResizeMode::Cubic) => "cubic",
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::HalfPixel) => {
            "half_pixel"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::PytorchHalfPixel) => {
            "pytorch_half_pixel"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::AlignCorners) => {
            "align_corners"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::Asymmetric) => {
            "asymmetric"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::TfCropAndResize) => {
            "tf_crop_and_resize"
        }
        OnnxChoice::NearestMode(OnnxNearestMode::RoundPreferFloor) => "round_prefer_floor",
        OnnxChoice::NearestMode(OnnxNearestMode::RoundPreferCeil) => "round_prefer_ceil",
        OnnxChoice::NearestMode(OnnxNearestMode::Floor) => "floor",
        OnnxChoice::NearestMode(OnnxNearestMode::Ceil) => "ceil",
        OnnxChoice::PadMode(OnnxPadMode::Constant) => "constant",
        OnnxChoice::PadMode(OnnxPadMode::Reflect) => "reflect",
        OnnxChoice::PadMode(OnnxPadMode::Edge) => "edge",
        OnnxChoice::PadMode(OnnxPadMode::Wrap) => "wrap",
        OnnxChoice::Unrecognized => "<unrecognized>",
    }
}

fn value_text(value: &OnnxNormalizedValue) -> String {
    match value {
        OnnxNormalizedValue::Float(value) => format!("{value:?}"),
        OnnxNormalizedValue::Int(value) => value.to_string(),
        OnnxNormalizedValue::Ints(values) => format!(
            "[{}]",
            values
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        OnnxNormalizedValue::Choice(choice) => choice_text(*choice).to_owned(),
        OnnxNormalizedValue::Default => "default".to_owned(),
        // S2's Constant attributes; no S1 corpus case reaches them.
        OnnxNormalizedValue::Tensor { .. } => "tensor".to_owned(),
        OnnxNormalizedValue::SparseTensor => "sparse_tensor".to_owned(),
    }
}

fn shape_text(shape: &[u64]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn declared_dims(
    document: &ModelDocument<'_>,
) -> (BTreeMap<String, Vec<u64>>, BTreeMap<String, Vec<u64>>) {
    let static_dims = |body: Option<&TypeBody<'_>>| -> Option<Vec<u64>> {
        match body? {
            TypeBody::Tensor {
                shape: Some(shape), ..
            } => shape
                .iter()
                .map(|dimension| match dimension {
                    Dimension::Value { value, .. } => Some(*value),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    };
    let graph = document.graph();
    let mut known = BTreeMap::new();
    for value in graph.inputs() {
        if let Some(dims) = static_dims(value.type_document().and_then(|t| t.body())) {
            known.insert(value.name().to_owned(), dims);
        }
    }
    for tensor in graph.initializers() {
        known.insert(
            tensor.name().unwrap_or("").to_owned(),
            tensor.shape().to_vec(),
        );
    }
    let mut declared = BTreeMap::new();
    for value in graph.outputs().iter().chain(graph.value_info()) {
        if let Some(dims) = static_dims(value.type_document().and_then(|t| t.body())) {
            declared.insert(value.name().to_owned(), dims);
        }
    }
    (known, declared)
}

fn initializer_values(document: &ModelDocument<'_>, name: &str) -> Option<(Vec<i64>, Vec<f32>)> {
    let tensor = document
        .graph()
        .initializers()
        .iter()
        .find(|tensor| tensor.name() == Some(name))?;
    let Payload::Raw(bytes) = tensor.payload() else {
        return None;
    };
    let ints = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect();
    let floats = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    Some((ints, floats))
}

/// The accepted nodes in the oracle's notation, with each node's declared output shape computed by
/// the entry's rule (contract section 6), and the declared-shape check of the oracle.
fn node_lines(
    document: &ModelDocument<'_>,
    nodes: &[tenta_model_runtime::OnnxNodeSchema],
) -> (Vec<String>, usize, usize) {
    let (mut shapes, declared) = declared_dims(document);
    let mut lines = Vec::new();
    for (index, (node, schema)) in document.graph().nodes().iter().zip(nodes).enumerate() {
        let entry = schema.entry();
        let mut attributes: Vec<(&str, String)> = entry
            .attributes
            .iter()
            .zip(schema.record().values())
            .map(|(attribute, value)| (attribute.name, value_text(value)))
            .collect();
        attributes.sort();
        let attributes = if attributes.is_empty() {
            "-".to_owned()
        } else {
            attributes
                .iter()
                .map(|(name, value)| format!("{name}={value}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let inputs: Vec<Vec<u64>> = node
            .inputs()
            .iter()
            .map(|name| shapes.get(*name).cloned().unwrap_or_default())
            .collect();
        let inputs: Vec<&[u64]> = inputs.iter().map(Vec::as_slice).collect();
        let shape_constant = match entry.op_type {
            "Reshape" => initializer_values(document, node.inputs()[1]).map(|(ints, _)| ints),
            _ => None,
        };
        let scales = match entry.op_type {
            "Resize" => initializer_values(document, node.inputs()[2]).map(|(_, floats)| floats),
            _ => None,
        };
        let rule_constant = match (&shape_constant, &scales) {
            (Some(shape), _) => Some(OnnxRuleConstant::Shape(shape)),
            (_, Some(scales)) => Some(OnnxRuleConstant::Scales(scales)),
            _ => None,
        };
        let out = declared_output_shape(entry, schema.record(), &inputs, rule_constant)
            .expect("the declared rule answers");
        lines.push(format!(
            "node {index} {}-{} {attributes} -> {}",
            entry.op_type,
            entry.since,
            shape_text(&out)
        ));
        shapes.insert(node.outputs()[0].to_owned(), out);
    }
    let mut checked = 0;
    let mut mismatched = 0;
    for (name, dims) in &declared {
        if let Some(inferred) = shapes.get(name) {
            checked += 1;
            if inferred != dims {
                mismatched += 1;
            }
        }
    }
    (lines, checked, mismatched)
}

/// Runs one input through the whole load with a recording lender and compares everything with its
/// golden block; returns the construction's outcome for further checks.
fn check_case(name: &str, bytes: &[u8], golden: &CaseGolden) {
    let mut construction = schema_construction(bytes, ModelLoadBudget::recording(DEFAULT));
    let reply = run(&mut construction);
    let requests = schema_requests(&construction);
    assert_eq!(requests.len(), golden.events, "{name}: events");
    assert_eq!(total(&requests), golden.totals, "{name}: Schema charge");
    if golden.outcome == "Ok" {
        assert_eq!(reply, Ok(()), "{name}");
    } else {
        assert_eq!(
            reply,
            Err(ModelLoadInterrupted::Builder {
                phase: ConstructionPhase::Schema
            }),
            "{name}"
        );
    }
    let document = construction.source().document();
    let graph_nodes = document.graph().nodes().len();
    let outcome = construction.into_outcome();
    match &outcome {
        ModelGraphOutcome::Complete(retained) => {
            assert_eq!(golden.outcome, "Ok", "{name}");
            let graph = retained.construction().result().expect("result");
            let nodes = graph.schema().nodes();
            assert_eq!(nodes.len(), graph_nodes, "{name}");
            let document = retained.construction().source().document();
            let (lines, checked, mismatched) = node_lines(document, nodes);
            assert_eq!(lines, golden.nodes, "{name}: records and shapes");
            assert_eq!(
                (checked, mismatched),
                (golden.checked, golden.mismatched),
                "{name}"
            );
        }
        ModelGraphOutcome::Interrupted(retained) => {
            let construction = retained.construction();
            let refusal = match construction.cause() {
                Some(ModelGraphCauseView::Builder(OnnxSchemaBuildRefusal::Schema(refusal))) => {
                    refusal
                }
                other => panic!("{name}: a Schema refusal, found {other:?}"),
            };
            assert_eq!(refusal_text(refusal), golden.outcome, "{name}");
            // Nothing after the refusing event is charged: the last Schema site is the refusal's.
            let last = requests.last().expect("a refusing event").0;
            assert_eq!(last.item, refusal.node(), "{name}: refusing node");
            assert_eq!(
                Some(last),
                construction.partial().schema().site(),
                "{name}: the partial records the last site"
            );
            assert_eq!(
                Some(construction.partial().schema().nodes().len()),
                golden.resolved_before,
                "{name}: nodes retained before the refusal"
            );
            assert!(construction.result().is_none());
            assert_eq!(construction.body().charges().cause(), None);
        }
    }
}

// =================================================================================================
// Controls
// =================================================================================================

#[test]
fn the_s1_fixture_copy_is_byte_identical_to_the_packet() {
    verify_manifest("s1-onnx", S1_MANIFEST_SHA256, S1_FIXTURE_FILES);
}

/// The reader observation of the packet: 53 × `Ok`, the reader precondition r01 refused.
#[test]
fn todays_reader_matches_the_packets_observation() {
    let text = std::fs::read_to_string(dir().join("reader-observation.txt")).expect("observation");
    let mut seen = 0;
    for line in text.lines() {
        let (file, observation) = line.split_once(' ').expect("file observation");
        let bytes = std::fs::read(dir().join(file)).expect("listed file");
        let read = read_model(&bytes, "model.onnx", &[], &mut budget());
        match observation {
            "read default=Ok" => assert!(read.is_ok(), "{file}"),
            "read default=Err(Conflict)" => assert_eq!(read.err(), Some(OnnxError::Conflict)),
            other => panic!("unknown observation {other}"),
        }
        seen += 1;
    }
    assert_eq!(seen, 54);
}

/// The table's S1 entries (admitted subset `-s1-`); S2 appended Identity-1 and Constant-11.
fn s1_entries() -> impl Iterator<Item = &'static OnnxSchemaEntry> {
    ONNX_SCHEMA_TABLE
        .iter()
        .filter(|entry| entry.admitted.contains("-s1-"))
}

/// C1: every census row whose operator is in the table resolves to the table's `since_version`.
#[test]
fn c1_the_schema_resolution_table_agrees_with_the_embedded_version_lists() {
    let text =
        std::fs::read_to_string(dir().join("schema-resolution-20261004.txt")).expect("table");
    let mut in_table = 0;
    let mut outside = 0;
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let columns: Vec<&str> = line.split(" | ").collect();
        let (op, import, since) = (columns[0], columns[1], columns[2]);
        let import: u64 = import.parse().expect("import");
        // S1's eight operators; S2's Identity and Constant are checked by the S2 harness (C2).
        if operator_versions(1, op).is_some() && s1_entries().any(|entry| entry.op_type == op) {
            assert_eq!(
                select_version(1, op, import),
                Some(since.parse().expect("since")),
                "{op} at {import}"
            );
            in_table += 1;
        } else {
            outside += 1;
        }
    }
    assert_eq!(in_table + outside, 136);
    assert_eq!(in_table, 37);
}

/// C1b: the embedded version lists equal the goldens (changelog, cross-checked against
/// `Operators.md` by the oracle).
#[test]
fn c1b_the_embedded_version_lists_equal_the_specification() {
    let goldens = Goldens::load();
    assert_eq!(goldens.versions.len(), 8);
    for entry in s1_entries() {
        let list: Vec<String> = entry.versions.iter().map(u64::to_string).collect();
        assert_eq!(
            Some(&list.join(",")),
            goldens.versions.get(entry.op_type),
            "{}",
            entry.op_type
        );
    }
}

/// C12: each entry's canonical text and SHA-256 equal the frozen goldens; a changed admitted
/// identifier changes the hash.
#[test]
fn c12_the_schema_texts_and_hashes_equal_the_goldens() {
    let goldens = Goldens::load();
    assert_eq!(goldens.schemas.len(), 8);
    for entry in s1_entries() {
        let key = format!("ai.onnx/{}/{}", entry.op_type, entry.since);
        let (digest, text) = goldens.schemas.get(&key).expect("golden schema");
        assert_eq!(&entry.canonical_text(), text, "{key}");
        assert_eq!(
            &sha256_hex(entry.canonical_text().as_bytes()),
            digest,
            "{key}"
        );
        let widened = OnnxSchemaEntry {
            admitted: "widened-s7-v1",
            ..*entry
        };
        assert_ne!(&sha256_hex(widened.canonical_text().as_bytes()), digest);
    }
}

/// C7, inverted by S3 (TF-P02-080 S3 contract 2.1): a bare registry still knows none of the
/// entries, and after `register_onnx_entries` every entry resolves under the identity S1 spelled.
#[test]
fn c7_every_entry_resolves_once_s3_registers_it() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    let ids: Vec<RegisteredSemanticId> = ONNX_SCHEMA_TABLE
        .iter()
        .map(|entry| {
            let digest: [u8; 32] = Sha256::digest(entry.canonical_text().as_bytes()).into();
            RegisteredSemanticId::new(
                SemanticNamespace::new("onnx").expect("namespace"),
                SemanticName::new(&entry.op_type.to_ascii_lowercase()).expect("name"),
                SemanticVersion::new(u32::try_from(entry.since).expect("since")),
                ContentHash::new(SchemaId::new("onnx-schema", 1).expect("schema"), digest),
            )
        })
        .collect();
    for (entry, id) in ONNX_SCHEMA_TABLE.iter().zip(&ids) {
        assert!(registry.resolve_operation(id).is_err(), "{}", entry.op_type);
    }
    tenta_ir::onnx_registry::register_onnx_entries(&mut registry).expect("registered");
    for (entry, id) in ONNX_SCHEMA_TABLE.iter().zip(&ids) {
        assert!(registry.resolve_operation(id).is_ok(), "{}", entry.op_type);
    }
}

/// C2, C3, C4, C13: every corpus case meets its golden outcome, records, declared shapes, charge
/// and event count; a refusal charges nothing after its refusing event.
#[test]
fn c2_c3_c4_every_corpus_case_meets_its_golden() {
    let goldens = Goldens::load();
    assert_eq!(goldens.cases.len(), 53);
    for (name, golden) in &goldens.cases {
        // The packet's golden for this case is the version 1 table's refusal; the Conv amendment (profile
        // version 6) admits a dilated Conv, and `a_dilated_conv_is_admitted_since_version_six` holds it.
        if SUPERSEDED_BY_VERSION_SIX.contains(&name.as_str()) {
            continue;
        }
        let bytes = std::fs::read(dir().join(name)).expect("case");
        check_case(name, &bytes, golden);
    }
}

/// Packet cases whose golden is a version 1 refusal that a later profile version lifts. The packet's goldens file
/// is unchanged (the fixture copies must equal it); the case is checked below instead.
const SUPERSEDED_BY_VERSION_SIX: [&str; 1] = ["n02_conv_dilation_2.onnx"];

/// The packet refused `dilations = [2, 2]` (`AttributeNotAdmitted`) under the version 1 Conv; the wider Conv-11 of
/// profile version 6 admits it, so the case now completes the schema phase with its Conv node.
#[test]
fn a_dilated_conv_is_admitted_since_version_six() {
    let bytes = std::fs::read(dir().join("n02_conv_dilation_2.onnx")).expect("case");
    let mut construction = schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
    assert_eq!(run(&mut construction), Ok(()));
    let outcome = construction.into_outcome();
    match &outcome {
        ModelGraphOutcome::Complete(retained) => {
            let graph = retained.construction().result().expect("result");
            assert_eq!(graph.schema().nodes().len(), 1);
        }
        _ => panic!("the dilated Conv completes"),
    }
}

/// The charge contract's composition: the Schema requests are exactly the usage the phase adds to
/// the B1 whole load (no other phase changes), for an accepted and a refused case.
#[test]
fn the_schema_charge_is_the_whole_load_minus_b1() {
    for name in ["p02_conv_dense_3x3.onnx", "n27_second_node_refused.onnx"] {
        let bytes = std::fs::read(dir().join(name)).expect("case");
        let b1 = association_only_usage(&bytes);
        let mut construction = schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
        let _ = run(&mut construction);
        let usage = construction.body().charges().usage();
        let phase = total(&schema_requests(&construction));
        assert_eq!(
            charge(
                usage.objects - b1.objects,
                usage.text_bytes - b1.text_bytes,
                usage.work - b1.work,
                usage.shape_slots - b1.shape_slots
            ),
            phase,
            "{name}"
        );
    }
}

/// The charge order of contract section 3 on one node, event by event: ResolveNode, one
/// CheckAttribute per present attribute in node order, NormalizeAttributes, AdmitSubset (charge
/// table section 3's worked example, `(14, 77, 245, 0)`).
#[test]
fn the_conv_worked_example_charges_in_order() {
    let bytes = std::fs::read(dir().join("p02_conv_dense_3x3.onnx")).expect("case");
    let mut construction = schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
    run(&mut construction).expect("p02 completes");
    let requests = schema_requests(&construction);
    use ConstructionChargeEvent as Event;
    let expected = [
        (Event::ResolveNode, charge(2, 4, 28, 0)),
        (Event::CheckAttribute, charge(1, 13, 43, 0)),
        (Event::CheckAttribute, charge(1, 9, 26, 0)),
        (Event::CheckAttribute, charge(1, 16, 55, 0)),
        (Event::CheckAttribute, charge(1, 8, 25, 0)),
        (Event::CheckAttribute, charge(1, 11, 35, 0)),
        (Event::NormalizeAttributes, charge(6, 0, 16, 0)),
        (Event::AdmitSubset, charge(1, 16, 17, 0)),
    ];
    let observed: Vec<_> = requests
        .iter()
        .map(|(site, units)| (site.event, *units))
        .collect();
    assert_eq!(observed, expected);
    assert_eq!(total(&requests), charge(14, 77, 245, 0));
}

/// C13: packed and unpacked lists (p02, p18) and an empty bias name (p17) give identical records
/// and charges.
#[test]
fn c13_list_encodings_and_empty_names_charge_identically() {
    let mut seen = Vec::new();
    for name in [
        "p02_conv_dense_3x3.onnx",
        "p18_conv_unpacked_ints.onnx",
        "p17_conv_empty_bias_name.onnx",
    ] {
        let bytes = std::fs::read(dir().join(name)).expect("case");
        let mut construction = schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
        run(&mut construction).expect("completes");
        let requests: Vec<_> = schema_requests(&construction)
            .into_iter()
            .map(|(site, units)| (site.event, units))
            .collect();
        let records: Vec<_> = construction
            .result()
            .expect("result")
            .schema()
            .nodes()
            .iter()
            .map(|node| node.record().clone())
            .collect();
        seen.push((requests, records));
    }
    assert_eq!(seen[0], seen[1]);
    assert_eq!(seen[0], seen[2]);
}

/// C6 on p02: one unit of work short refuses at the last event (AdmitSubset of node 0) with a
/// Budget stop at Schema and the lender's first cause; the exact total completes.
#[test]
fn c6_the_charge_frontier_on_p02() {
    let bytes = std::fs::read(dir().join("p02_conv_dense_3x3.onnx")).expect("case");
    let mut exact = schema_construction(&bytes, ModelLoadBudget::new(DEFAULT));
    run(&mut exact).expect("completes");
    let whole = exact.body().charges().usage();

    let mut exact = schema_construction(
        &bytes,
        ModelLoadBudget::new(ConstructionCharge {
            work: whole.work,
            ..DEFAULT
        }),
    );
    assert_eq!(run(&mut exact), Ok(()));

    let mut short = schema_construction(
        &bytes,
        ModelLoadBudget::new(ConstructionCharge {
            work: whole.work - 1,
            ..DEFAULT
        }),
    );
    assert_eq!(
        run(&mut short),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Schema
        })
    );
    let body = short.body();
    match body.charges().cause() {
        Some(ConstructionChargeRefusal::LimitExceeded { site, .. }) => assert_eq!(
            *site,
            ConstructionChargeSite::new(
                ConstructionPhase::Schema,
                ConstructionChargeEvent::AdmitSubset,
                0
            )
        ),
        other => panic!("the lender's first cause, found {other:?}"),
    }
    assert_eq!(
        body.interruption(),
        Some(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Schema
        })
    );
    // The refused event is not counted, and nothing after it runs: node 0 is not retained.
    assert!(short.partial().schema().nodes().is_empty());
    assert_eq!(
        short.partial().schema().site(),
        Some(ConstructionChargeSite::new(
            ConstructionPhase::Schema,
            ConstructionChargeEvent::AdmitSubset,
            0
        ))
    );
    assert!(matches!(
        short.cause(),
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Budget(_)))
    ));
}

/// C8: n27 is refused at node 1: the construction is Interrupted, retains node 0's record, node
/// 1's typed refusal as the first cause, the B1 associations, and the caller's original bytes.
#[test]
fn c8_custody_after_a_refusal_at_node_1() {
    let bytes = std::fs::read(dir().join("n27_second_node_refused.onnx")).expect("case");
    let mut construction = schema_construction(&bytes, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run(&mut construction),
        Err(ModelLoadInterrupted::Builder {
            phase: ConstructionPhase::Schema
        })
    );
    let ModelGraphOutcome::Interrupted(retained) = construction.into_outcome() else {
        panic!("Interrupted");
    };
    let construction = retained.construction();
    let partial = construction.partial();
    assert_eq!(partial.schema().nodes().len(), 1);
    assert_eq!(partial.schema().nodes()[0].entry().op_type, "Relu");
    assert!(
        partial.association_result().is_some(),
        "the B1 associations are retained"
    );
    match construction.cause() {
        Some(ModelGraphCauseView::Builder(OnnxSchemaBuildRefusal::Schema(refusal))) => {
            assert_eq!(refusal.node(), 1);
            assert_eq!(
                refusal.kind(),
                &OnnxSchemaRefusalKind::AttributeNotAdmitted {
                    op_type: "Conv".to_owned(),
                    attribute: "auto_pad".to_owned(),
                }
            );
        }
        other => panic!("node 1's refusal, found {other:?}"),
    }
    // The retained document is the caller's: every op type borrows the caller's allocation.
    let span = bytes.as_ptr() as usize..bytes.as_ptr() as usize + bytes.len();
    for node in construction.source().document().graph().nodes() {
        assert!(span.contains(&(node.op_type().as_ptr() as usize)));
    }
}

/// C9: a panic injected at the third CheckAttribute of node 0 (p02) is caught by the build stage:
/// the payload the lender raised is the one the body holds (address, no downcast), no node is
/// completed, and the site of the panicking event is recorded.
#[test]
fn c9_custody_after_a_panic() {
    let bytes = std::fs::read(dir().join("p02_conv_dense_3x3.onnx")).expect("case");
    let at = ConstructionChargeSite::new(
        ConstructionPhase::Schema,
        ConstructionChargeEvent::CheckAttribute,
        0,
    );
    let mut construction =
        schema_construction(&bytes, ModelLoadBudget::panicking_at(DEFAULT, at, 3, 0x51));
    assert_eq!(
        run(&mut construction),
        Err(ModelLoadInterrupted::Panic {
            phase: ConstructionPhase::Build
        })
    );
    let raised = construction.body().charges().raised_payload_address();
    assert!(raised.is_some());
    match construction.cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Panic(payload))) => {
            assert_eq!(Some(payload.address()), raised);
        }
        other => panic!("the raw payload, found {other:?}"),
    }
    assert!(construction.partial().schema().nodes().is_empty());
    assert_eq!(construction.partial().schema().site(), Some(at));
    assert!(construction.partial().association_result().is_some());
    assert!(matches!(
        construction.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
}

/// C10 (erratum E-2): the Schema phase runs only inside the build stage, after SourceAssociations
/// completed on the same construction. A second build is refused by B1's build fence: the body's
/// cause is `LoadProtocol { phase: Build, violation: Reentry }`, the reply `Refused { Build }`,
/// usage and the deposited result are unchanged, and the outcome becomes Interrupted.
#[test]
fn c10_a_second_build_is_fenced() {
    let bytes = std::fs::read(dir().join("p09_relu.onnx")).expect("case");
    let mut construction = schema_construction(&bytes, ModelLoadBudget::new(DEFAULT));
    run(&mut construction).expect("completes");
    let usage = construction.body().charges().usage();
    assert_eq!(
        MappedStage::build(&mut construction),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Build
        })
    );
    match construction.body().cause() {
        Some(ModelLoadCauseView::Refusal(ModelRuntimeRefusal::LoadProtocol {
            phase,
            violation,
        })) => {
            assert_eq!(*phase, ConstructionPhase::Build);
            assert_eq!(*violation, LoadProtocolViolation::Reentry);
        }
        other => panic!("the build fence's protocol refusal, found {other:?}"),
    }
    assert_eq!(construction.body().charges().usage(), usage);
    assert_eq!(
        construction
            .result()
            .expect("result")
            .schema()
            .nodes()
            .len(),
        1
    );
    let ModelGraphOutcome::Interrupted(retained) = construction.into_outcome() else {
        panic!("a reentered build selects Interrupted");
    };
    assert!(retained.construction().result().is_some());
}

/// C11: resolving the same input twice gives identical records and charges.
#[test]
fn c11_determinism() {
    for name in ["p11_resize_nearest_x2.onnx", "n27_second_node_refused.onnx"] {
        let bytes = std::fs::read(dir().join(name)).expect("case");
        let runs: Vec<_> = (0..2)
            .map(|_| {
                let mut construction =
                    schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
                let reply = run(&mut construction);
                let records: Vec<_> = construction
                    .partial()
                    .schema()
                    .nodes()
                    .iter()
                    .map(|node| node.record().clone())
                    .collect();
                (reply, schema_requests(&construction), records)
            })
            .collect();
        assert_eq!(runs[0], runs[1], "{name}");
    }
}

fn yunet() -> Option<Vec<u8>> {
    let Ok(bytes) = std::fs::read(yunet_path_file()) else {
        eprintln!(
            "skipped: YuNet is not present at {yunet_path_file} (packet corpus.md section 1)",
            yunet_path_file = yunet_path_file()
        );
        return None;
    };
    assert_eq!(sha256_hex(&bytes), YUNET_SHA256, "YuNet's pinned SHA-256");
    Some(bytes)
}

/// C5 (and C6, C9 on YuNet): 106 nodes resolve to their golden records, every exporter-written
/// shape is reproduced, and the Schema charge is `(958, 5367, 16819, 0)` in 619 events with the
/// golden per-kind totals. Read in place; skipped when the file is absent.
#[test]
fn c5_yunet_whole_document() {
    let Some(bytes) = yunet() else { return };
    let goldens = Goldens::load();
    let mut construction = schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
    run(&mut construction).expect("YuNet completes");
    let requests = schema_requests(&construction);
    assert_eq!(requests.len(), goldens.yunet.events);
    assert_eq!(total(&requests), goldens.yunet.totals);
    assert_eq!(total(&requests), charge(958, 5367, 16819, 0));
    let mut kinds: BTreeMap<String, (usize, ConstructionCharge)> = BTreeMap::new();
    for (site, units) in &requests {
        let entry = kinds
            .entry(format!("{:?}", site.event))
            .or_insert((0, charge(0, 0, 0, 0)));
        entry.0 += 1;
        entry.1 = charge(
            entry.1.objects + units.objects,
            entry.1.text_bytes + units.text_bytes,
            entry.1.work + units.work,
            entry.1.shape_slots + units.shape_slots,
        );
    }
    assert_eq!(kinds, goldens.yunet_kinds);
    let document = construction.source().document();
    let nodes = construction.result().expect("result").schema().nodes();
    assert_eq!(nodes.len(), 106);
    let (_, checked, mismatched) = node_lines(document, nodes);
    assert_eq!((checked, mismatched), (106, 0));
    assert_eq!(
        (checked, mismatched),
        (goldens.yunet.checked, goldens.yunet.mismatched)
    );

    // C6 on YuNet: one unit of work short stops at the last event.
    let whole = construction.body().charges().usage();
    let mut short = schema_construction(
        &bytes,
        ModelLoadBudget::new(ConstructionCharge {
            work: whole.work - 1,
            ..DEFAULT
        }),
    );
    assert_eq!(
        run(&mut short),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Schema
        })
    );
    assert_eq!(short.partial().schema().nodes().len(), 105);
}

/// C9 on YuNet: the contract's panic site `(Schema, CheckAttribute, item 0)`, occurrence 3.
#[test]
fn c9_yunet_panic_at_the_third_attribute_of_node_0() {
    let Some(bytes) = yunet() else { return };
    let at = ConstructionChargeSite::new(
        ConstructionPhase::Schema,
        ConstructionChargeEvent::CheckAttribute,
        0,
    );
    let mut construction =
        schema_construction(&bytes, ModelLoadBudget::panicking_at(DEFAULT, at, 3, 0x59));
    assert_eq!(
        run(&mut construction),
        Err(ModelLoadInterrupted::Panic {
            phase: ConstructionPhase::Build
        })
    );
    assert!(construction.partial().schema().nodes().is_empty());
    let raised = construction.body().charges().raised_payload_address();
    match construction.cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Panic(payload))) => {
            assert_eq!(Some(payload.address()), raised);
        }
        other => panic!("the raw payload, found {other:?}"),
    }
}

// =================================================================================================
// Two-node documents for the first-cause controls, encoded here with the packet generator's
// protobuf layout (IR 6, import `ai.onnx` 11, input `x` FLOAT [1,4,8,8]).
// =================================================================================================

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

fn value_info(name: &str) -> Vec<u8> {
    let shape: Vec<u8> = [1u64, 4, 8, 8]
        .iter()
        .flat_map(|dim| field(1, &scalar(1, *dim)))
        .collect();
    let tensor = [scalar(1, 1), field(2, &shape)].concat();
    [field(1, name.as_bytes()), field(2, &field(1, &tensor))].concat()
}

/// `[(op_type, input, output, attributes)]` chained from `x` to the last output.
fn two_nodes(nodes: [(&str, &str, &str, Vec<u8>); 2]) -> Vec<u8> {
    let mut graph = Vec::new();
    for (index, (op, input, output, attributes)) in nodes.iter().enumerate() {
        let node = [
            field(1, input.as_bytes()),
            field(2, output.as_bytes()),
            field(3, format!("n{index}").as_bytes()),
            field(4, op.as_bytes()),
            attributes.clone(),
        ]
        .concat();
        graph.extend(field(1, &node));
    }
    graph.extend(field(2, b"g"));
    graph.extend(field(11, &value_info("x")));
    graph.extend(field(12, &value_info(nodes[1].2)));
    let opset = [field(1, b""), scalar(2, 11)].concat();
    [scalar(1, 6), field(8, &opset), field(7, &graph)].concat()
}

fn unknown_alpha() -> Vec<u8> {
    let mut float = varint(2 << 3 | 5);
    float.extend(0.1f32.to_le_bytes());
    field(5, &[field(1, b"alpha"), scalar(20, 1), float].concat())
}

/// First cause: node 0 refuses (UnknownAttribute) and node 1 would refuse too (an unregistered
/// operator). The load's refusal is node 0's, nothing of node 1 is charged, and no record is kept.
#[test]
fn the_first_refusal_stops_the_load_and_stays_the_cause() {
    let bytes = two_nodes([
        ("Relu", "x", "r", unknown_alpha()),
        ("Foo", "r", "y", Vec::new()),
    ]);
    let mut construction = schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
    assert_eq!(
        run(&mut construction),
        Err(ModelLoadInterrupted::Builder {
            phase: ConstructionPhase::Schema
        })
    );
    let requests = schema_requests(&construction);
    assert!(
        requests.iter().all(|(site, _)| site.item == 0),
        "{requests:?}"
    );
    assert!(construction.partial().schema().nodes().is_empty());
    match construction.cause() {
        Some(ModelGraphCauseView::Builder(OnnxSchemaBuildRefusal::Schema(refusal))) => {
            assert_eq!(refusal.node(), 0);
            assert!(matches!(
                refusal.kind(),
                OnnxSchemaRefusalKind::UnknownAttribute { .. }
            ));
        }
        other => panic!("node 0's refusal, found {other:?}"),
    }
}

/// The lender's first cause is sticky: a budget stop at node 0's last event ends the load there,
/// with no request of node 1 and the lender's cause naming node 0.
#[test]
fn a_budget_stop_at_node_0_charges_nothing_of_node_1() {
    let bytes = two_nodes([
        ("Relu", "x", "r", Vec::new()),
        ("Relu", "r", "y", Vec::new()),
    ]);
    let mut whole = schema_construction(&bytes, ModelLoadBudget::recording(DEFAULT));
    run(&mut whole).expect("two Relu nodes complete");
    let requests = schema_requests(&whole);
    let node_1: u64 = requests
        .iter()
        .filter(|(site, _)| site.item == 1)
        .map(|(_, units)| units.work)
        .sum();
    let limit = whole.body().charges().usage().work - node_1 - 1;
    let mut short = schema_construction(
        &bytes,
        ModelLoadBudget::recording(ConstructionCharge {
            work: limit,
            ..DEFAULT
        }),
    );
    assert_eq!(
        run(&mut short),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Schema
        })
    );
    assert!(
        schema_requests(&short)
            .iter()
            .all(|(site, _)| site.item == 0)
    );
    match short.body().charges().cause() {
        Some(ConstructionChargeRefusal::LimitExceeded { site, .. }) => assert_eq!(site.item, 0),
        other => panic!("the lender's cause, found {other:?}"),
    }
    assert!(short.partial().schema().nodes().is_empty());
}
