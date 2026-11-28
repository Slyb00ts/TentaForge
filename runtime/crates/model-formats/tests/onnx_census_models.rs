// =============================================================================
// File: onnx_census_models.rs
// Description: Real-file controls for the three reader refusals the TF-P02-080 census found:
//              Silero VAD v5.1 (empty nested TypeProto), Supertonic-3 vector estimator
//              (dangling and repeated value_info) and Piper pl (graph semantic work). Each file
//              is read whole under the default limits. The files are not in the repository, so
//              the tests are ignored; a missing or different file fails loudly.
// Example: cargo test -p tenta-model-formats --test onnx_census_models -- --ignored
//          (directory override: TENTA_ONNX_MODELS=/path/to/onnx)
// =============================================================================

use tenta_model_formats::onnx::{
    ModelBudget, ModelDocument, OnnxBudget, OnnxGraphLimits, OnnxLimits, ProtoLimits,
    ScopeValidation, read_model,
};

fn default_directory_file() -> &'static str {
    tenta_test_models::path("onnx")
}

fn source(relative: &str) -> Vec<u8> {
    let directory =
        std::env::var("TENTA_ONNX_MODELS").unwrap_or_else(|_| default_directory_file().to_owned());
    let path = format!("{directory}/{relative}");
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("census model {path} is required and missing: {error}"))
}

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn read<'a>(bytes: &'a [u8], sha256: &str) -> (ModelDocument<'a>, ModelBudget) {
    let mut budget = ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
        OnnxGraphLimits::default(),
    );
    let document = read_model(bytes, "model.onnx", &[], &mut budget)
        .unwrap_or_else(|error| panic!("default-limit read refused: {error:?}"));
    assert_eq!(hex(document.sha256()), sha256, "a different file was read");
    assert_eq!(
        document.graph().scope_validation(),
        ScopeValidation::Checked
    );
    assert!(budget.usage.semantic_work <= OnnxGraphLimits::default().semantic_work);
    (document, budget)
}

#[test]
#[ignore = "needs <test models>/onnx/silero-vad-v5.1/silero_vad.onnx"]
fn silero_vad_v5_1_reads_whole_under_default_limits() {
    const SHA256: &str = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f";
    let bytes = source("silero-vad-v5.1/silero_vad.onnx");
    let (document, budget) = read(&bytes, SHA256);
    assert_eq!(budget.usage.graphs, 51);
    let mut empty = 0;
    let mut stack = vec![document.graph()];
    while let Some(graph) = stack.pop() {
        for value in graph.inputs().iter().chain(graph.outputs()) {
            if value
                .type_document()
                .is_some_and(|document| document.body().is_none())
            {
                empty += 1;
            }
        }
        for node in graph.nodes() {
            for attribute in node.attributes() {
                stack.extend(attribute.graphs());
            }
        }
    }
    assert_eq!(empty, 40, "the 40 nested outputs with `type {{}}`");
}

#[test]
#[ignore = "needs <test models>/onnx/tts-supertonic-3/vector_estimator.onnx"]
fn supertonic_vector_estimator_reads_whole_with_value_info_facts_pending() {
    const SHA256: &str = "883ac868ea0275ef0e991524dc64f16b3c0376efd7c320af6b53f5b780d7c61c";
    let bytes = source("tts-supertonic-3/vector_estimator.onnx");
    let (document, _) = read(&bytes, SHA256);
    let pending = document.graph().pending();
    let count = |feature: &str| {
        pending
            .iter()
            .filter(|field| field.feature() == feature)
            .count()
    };
    assert_eq!(count("value_info names no value in scope"), 228);
    assert_eq!(count("repeated identical value_info"), 62);
    assert_eq!(pending.len(), 290);
}

#[test]
#[ignore = "needs <test models>/onnx/tts-piper-pl-jarvis/pl_PL-jarvis_wg_glos-medium.onnx"]
fn piper_pl_reads_whole_under_default_semantic_work() {
    const SHA256: &str = "091a31fe9879302f28f79cb21fafe691f2689ac91ef6d5b30b228a87b1178d1b";
    let bytes = source("tts-piper-pl-jarvis/pl_PL-jarvis_wg_glos-medium.onnx");
    let (document, budget) = read(&bytes, SHA256);
    assert_eq!(budget.usage.nodes, 6_423);
    assert_eq!(document.graph().nodes().len(), 6_423);
    assert!(document.graph().pending().is_empty());
}
