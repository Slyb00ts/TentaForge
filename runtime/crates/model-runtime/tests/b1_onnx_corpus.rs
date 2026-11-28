// =============================================================================
// File: b1_onnx_corpus.rs
// Description: ONNX B1 on the ONNX corpus: unchanged reader, converter and registry observations,
//              the Graph-purpose path with the frozen inputs and its per-phase goldens, the
//              association builder's records and SourceAssociations goldens (O04), the h09 Bind
//              stop (D6), RegistryOnly goldens, the lifecycle fences L01-L03/L09/L10, the
//              Bind-refusal controls (r3-n1), B11/B12, X06, B15 and the pointer controls PP01-PP03,
//              PP08.
// Example: cargo test -p tenta-model-runtime --features fixture --test b1_onnx_corpus
// =============================================================================
#![cfg(feature = "fixture")]

//! The fixtures are byte copies of the accepted readiness packet's ONNX corpus
//! (`evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/corpus/onnx/`). Every source is
//! an `OnnxSourceConstruction` holding the original document read from bytes the test owns, so
//! every name and range the load keeps can be checked against the caller's own allocation. Every
//! limit is an absolute prepare-time limit (charge contract section 8a). Payload checks compare
//! addresses through `RetainedPanicView`; no test downcasts.

mod b1_support;

use b1_support::{Goldens, charge, delta, fixture_dir, verify_manifest};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use tenta_core_types::{ContentHash, CoreError, SchemaId};
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionChargeCategory, ConstructionChargeEvent,
    ConstructionChargeRefusal, ConstructionChargeSite, ConstructionCharges, ConstructionPhase,
};
use tenta_model_formats::onnx::{
    FunctionLocalValidation, FunctionLogicalDimension, GraphDocument, ModelBudget, ModelDocument,
    OnnxBudget, OnnxGraphLimits, OnnxLimits, OperatorCoverage, ProtoLimits, read_model,
    validate_function_locals,
};
use tenta_model_runtime::{
    ArtifactStage, CanonicalTensorMapping, CanonicalTensorName, ComponentCheck, ComponentId,
    ComponentKind, LoadProtocolViolation, ManifestStage, MappedStage, ModelComponentRef,
    ModelGraphBuildInput, ModelGraphBuildTarget, ModelGraphBuilder, ModelGraphCauseView,
    ModelGraphConstruction, ModelGraphOutcome, ModelLoadBody, ModelLoadBudget, ModelLoadCauseView,
    ModelLoadInterrupted, ModelLoadOutcome, ModelLoadPhaseState, ModelLoadPurpose, ModelLoadSource,
    ModelLoadSourceCauseView, ModelLoadStep, ModelMappingInput, ModelRuntimeRefusal,
    OnnxAssociationBuilder, OnnxAssociationPartial, OnnxConversionStep, OnnxInputSlot,
    OnnxOutputSlot, OnnxProducer, OnnxSourceAssociations, OnnxSourceConstruction, OnnxTensorPart,
    OnnxValueRole, OnnxWeightSource, RegistryStage, TensorRegistry, WeightArtifactFormat,
    WeightArtifactSource,
};
use tenta_quant::SemanticName;

/// SHA-256 of `tests/fixtures/b1-onnx/MANIFEST.sha256`.
const ONNX_MANIFEST_SHA256: &str =
    "f694e1508e87fae3561758644d800f1a2b04960d2ba2d93d7c3456f187fc3fc2";

const DEFAULT: ConstructionCharge = ConstructionBudget::DEFAULT_LIMITS;

/// Every ONNX hash has the 13-byte domain `onnx-artifact` and every format owns 12 bytes, so
/// `ArtifactRead` is `(1,12,13,0)` and `BindChecks` `(2, max(10, 13 + 13), 36 + 12, 0)`.
const ARTIFACT_AND_BIND: ConstructionCharge = ConstructionCharge::new(3, 38, 61, 0);

fn budget() -> ModelBudget {
    ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).expect("budget"),
        OnnxGraphLimits::default(),
    )
}

fn sorted(dir: &Path, extension: &str) -> Vec<PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .expect("corpus directory")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == extension))
        .collect();
    paths.sort();
    paths
}

/// The primary bytes and the sidecars (`<case>.<name>.bin` passed as artifact `<name>.bin`).
fn inputs(dir: &Path, stem: &str) -> (Vec<u8>, Vec<(String, Vec<u8>)>) {
    let primary = std::fs::read(dir.join(format!("{stem}.onnx"))).expect("primary bytes");
    let mut sidecars = Vec::new();
    for sidecar in sorted(dir, "bin") {
        let name = sidecar
            .file_name()
            .expect("name")
            .to_string_lossy()
            .into_owned();
        if let Some(member) = name.strip_prefix(&format!("{stem}.")) {
            sidecars.push((member.to_owned(), std::fs::read(&sidecar).expect("sidecar")));
        }
    }
    (primary, sidecars)
}

/// The bytes of one case, owned by the test for the whole load: the primary file and the
/// sidecars (`<case>.<name>.bin` passed as artifact `<name>.bin`).
struct CaseBytes {
    primary: Vec<u8>,
    sidecars: Vec<(String, Vec<u8>)>,
}

impl CaseBytes {
    fn read(dir: &Path, stem: &str) -> Self {
        let (primary, sidecars) = inputs(dir, stem);
        Self { primary, sidecars }
    }

    /// A corpus case by label (`h01_…` or `predecessor33/…`).
    fn case(case: &str) -> Self {
        match case.strip_prefix("predecessor33/") {
            Some(stem) => Self::read(&onnx_dir().join("predecessor33"), stem),
            None => Self::read(&onnx_dir(), case),
        }
    }

    /// Today's reader on these bytes.
    fn document(&self) -> ModelDocument<'_> {
        let artifacts: Vec<(&str, &[u8])> = self
            .sidecars
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        read_model(&self.primary, "model.onnx", &artifacts, &mut budget())
            .expect("the reader admits it")
    }

    /// The original document held and converted.
    fn converted(&self) -> OnnxSourceConstruction<'_> {
        let mut construction = OnnxSourceConstruction::holding(self.document());
        OnnxWeightSource::of(&mut construction).expect("the converter admits it");
        construction
    }

    /// The address range of the primary allocation.
    fn primary_span(&self) -> std::ops::Range<usize> {
        let start = self.primary.as_ptr() as usize;
        start..start + self.primary.len()
    }
}

/// The completed source a construction lends.
fn completed<'c>(construction: &'c OnnxSourceConstruction<'_>) -> &'c OnnxWeightSource {
    construction.completed().expect("a completed source")
}

/// The typed refusal a source construction holds as its cause.
fn source_refusal<'c>(construction: &'c OnnxSourceConstruction<'_>) -> &'c ModelRuntimeRefusal {
    match construction.cause() {
        Some(ModelLoadSourceCauseView::Refusal(refusal)) => refusal,
        other => panic!("a typed source refusal, found {other:?}"),
    }
}

fn onnx_dir() -> PathBuf {
    fixture_dir("b1-onnx")
}

/// `(directory, label)` of the two corpus directories.
fn directories() -> [(PathBuf, &'static str); 2] {
    [
        (onnx_dir(), ""),
        (onnx_dir().join("predecessor33"), "predecessor33/"),
    ]
}

const fn site(
    phase: ConstructionPhase,
    event: ConstructionChargeEvent,
    item: u64,
) -> ConstructionChargeSite {
    ConstructionChargeSite::new(phase, event, item)
}

fn refusal<S: ModelLoadSource>(body: &ModelLoadBody<S>) -> Option<&ModelRuntimeRefusal> {
    match body.cause() {
        Some(ModelLoadCauseView::Refusal(refusal)) => Some(refusal),
        _ => None,
    }
}

fn address<T: ?Sized>(value: &T) -> *const () {
    std::ptr::from_ref(value).cast::<()>()
}

/// The frozen component (corpus.md section 5.5): `b1-onnx/v1`, Target, artifact version 1, and
/// the converted source's own artifact hash and format.
fn frozen_component(source: &OnnxSourceConstruction<'_>) -> ModelComponentRef {
    let source = completed(source);
    ModelComponentRef::new(
        ComponentId::parse("b1-onnx", 1).expect("frozen component id"),
        ComponentKind::Target,
        source.artifact_hash().clone(),
        1,
        source.format().clone(),
    )
}

/// The frozen explicit mapping `t{j}` → the registry's j-th name, read from the recorded
/// Graph-purpose line of the case so it is built before `prepare`.
fn frozen_mapping(case: &str) -> CanonicalTensorMapping {
    let text =
        std::fs::read_to_string(onnx_dir().join("expected-graph-path.txt")).expect("graph path");
    let prefix = format!("graph-path {case}: ");
    let line = text
        .lines()
        .find(|line| line.starts_with(&prefix))
        .unwrap_or_else(|| panic!("graph-path line for {case}"));
    let mut mapping = CanonicalTensorMapping::new();
    if let Some(pairs) = line
        .split_once("mapping=[")
        .and_then(|(_, rest)| rest.split_once(']'))
        .map(|(pairs, _)| pairs)
    {
        for pair in pairs.split_whitespace() {
            let (canonical, source) = pair.split_once("->").expect("t{j}->name");
            mapping
                .map(
                    CanonicalTensorName::new(canonical).expect("frozen canonical name"),
                    source,
                )
                .expect("frozen mapping entry");
        }
    }
    mapping
}

fn graph_body<'s>(
    case: &str,
    source: OnnxSourceConstruction<'s>,
    limits: ConstructionCharge,
) -> ModelLoadBody<OnnxSourceConstruction<'s>> {
    let component = frozen_component(&source);
    ModelLoadBody::prepare(
        source,
        ModelLoadPurpose::Graph {
            component,
            mapping: ModelMappingInput::Explicit(frozen_mapping(case)),
            state_schema: Vec::new(),
        },
        ModelLoadBudget::new(limits),
    )
}

fn variant(debug: &str) -> &str {
    debug.split([' ', '{', '(']).next().unwrap_or_default()
}

// ---- fixtures and unchanged observations ------------------------------------------------------------

#[test]
fn the_onnx_fixture_copy_is_byte_identical_to_the_packet() {
    verify_manifest("b1-onnx", ONNX_MANIFEST_SHA256, 69);
}

/// The reader, converter and registry answer every case as observed before B1 (corpus.md
/// section 5.3): the migration changes none of their frontiers. The converter runs on the
/// retained construction and the registry on a `RegistryOnly` body.
#[test]
fn reader_converter_and_registry_observations_are_unchanged() {
    for (dir, _) in directories() {
        let mut actual = String::new();
        for path in sorted(&dir, "onnx") {
            let stem = path
                .file_stem()
                .expect("stem")
                .to_string_lossy()
                .into_owned();
            let bytes = CaseBytes::read(&dir, &stem);
            let artifacts: Vec<(&str, &[u8])> = bytes
                .sidecars
                .iter()
                .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
                .collect();
            let mut line = format!("{stem}: ");
            match read_model(&bytes.primary, "model.onnx", &artifacts, &mut budget()) {
                Err(error) => line.push_str(&format!("read=Err({error:?})")),
                Ok(document) => {
                    line.push_str("read=Ok");
                    let mut construction = OnnxSourceConstruction::holding(document);
                    match OnnxWeightSource::of(&mut construction) {
                        Err(stop) => {
                            assert_eq!(stop, ModelLoadInterrupted::Source, "{stem}");
                            line.push_str(&format!(
                                " convert=Err({:?})",
                                source_refusal(&construction)
                            ));
                        }
                        Ok(()) => {
                            let source = completed(&construction);
                            let tensors: Vec<String> = source
                                .tensors()
                                .iter()
                                .map(|tensor| {
                                    format!(
                                        "{}{:?}:{}",
                                        tensor.name(),
                                        tensor.dimensions(),
                                        variant(&format!("{:?}", tensor.payload()))
                                    )
                                })
                                .collect();
                            line.push_str(&format!(
                                " convert=Ok artifacts={} metadata={} tensors=[{}]",
                                source.source_artifacts().len(),
                                source.metadata().len(),
                                tensors.join(" ")
                            ));
                            let mut body = ModelLoadBody::prepare(
                                construction,
                                ModelLoadPurpose::RegistryOnly,
                                ModelLoadBudget::new(DEFAULT),
                            );
                            match TensorRegistry::of(&mut body) {
                                Ok(()) => line.push_str(&format!(
                                    " registry=Ok({})",
                                    body.registry().expect("registry").names().count()
                                )),
                                Err(_) => line.push_str(&format!(
                                    " registry=Err({:?})",
                                    refusal(&body).expect("refusal")
                                )),
                            }
                        }
                    }
                }
            }
            actual.push_str(&line);
            actual.push('\n');
        }
        let expected =
            std::fs::read_to_string(dir.join("expected-observation.txt")).expect("expected");
        assert_eq!(actual, expected, "{}", dir.display());
    }
}

/// Every healthy case's `RegistryOnly` golden (h09 included: a direct registry has no bind).
#[test]
fn every_healthy_case_meets_its_registry_only_golden() {
    let goldens = Goldens::load();
    let mut checked = 0;
    for (dir, label) in directories() {
        let expected =
            std::fs::read_to_string(dir.join("expected-observation.txt")).expect("expected");
        for line in expected.lines().filter(|line| line.contains("convert=Ok")) {
            let stem = line.split_once(": ").expect("stem").0;
            let case = format!("{label}{stem}");
            let bytes = CaseBytes::read(&dir, stem);
            let mut body = ModelLoadBody::prepare(
                bytes.converted(),
                ModelLoadPurpose::RegistryOnly,
                ModelLoadBudget::new(DEFAULT),
            );
            TensorRegistry::of(&mut body).expect("the registry builds");
            assert_eq!(body.charges().usage(), goldens.registry(&case), "{case}");
            assert!(
                matches!(body.into_outcome(), ModelLoadOutcome::RegistryComplete(_)),
                "{case}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 48);
}

// ---- the Graph purpose with the frozen inputs (corpus 5.5; charge table 5.4) ----------------------

/// Today's ordered path, now on one retained body: the recorded `expected-graph-path.txt` lines
/// are reproduced for all 48 healthy cases, and each phase's usage equals its whole-load golden
/// phase. h09 stops at Bind with `(3,38,61,0)` (D6).
#[test]
fn the_graph_path_reproduces_the_recorded_lines_and_the_phase_goldens() {
    let goldens = Goldens::load();
    let mut actual = String::new();
    for case in goldens.load_cases() {
        let bytes = CaseBytes::case(case);
        let mut body = graph_body(case, bytes.converted(), DEFAULT);
        let mut line = format!("graph-path {case}: component=b1-onnx/v1");
        let stage = ArtifactStage::of(&mut body);
        assert!(stage.is_ok(), "{case}: artifact");
        line.push_str(" artifact=Ok");
        match stage.and_then(ArtifactStage::bind) {
            Err(_) => {
                line.push_str(&format!(
                    " bind=Err({:?})",
                    refusal(&body).expect("bind refusal")
                ));
                assert_eq!(body.charges().usage(), goldens.load_total(case), "{case}");
                assert_eq!(body.charges().usage(), ARTIFACT_AND_BIND, "{case}");
                assert!(
                    goldens
                        .load_stop(case)
                        .is_some_and(|stop| stop.starts_with("Refused{Bind}")),
                    "{case}"
                );
            }
            Ok(_) => {
                line.push_str(" bind=Ok");
                let after_bind = body.charges().usage();
                assert_eq!(after_bind, ARTIFACT_AND_BIND, "{case}");
                let artifact = goldens.load_phase(case, "Artifact").expect("Artifact");
                let bind = goldens.load_phase(case, "Bind").expect("Bind");
                assert_eq!(b1_support::sum(artifact, bind), ARTIFACT_AND_BIND, "{case}");
                TensorRegistry::of(&mut body).expect("registry");
                let after_registry = body.charges().usage();
                assert_eq!(
                    Some(delta(after_registry, after_bind)),
                    goldens.load_phase(case, "Registry"),
                    "{case}: Registry"
                );
                let registry = body.registry().expect("registry");
                let pairs: Vec<String> = registry
                    .names()
                    .enumerate()
                    .map(|(index, name)| format!("t{index}->{name}"))
                    .collect();
                line.push_str(&format!(
                    " registry=Ok({}) mapping=[{}]",
                    registry.len(),
                    pairs.join(" ")
                ));
                CanonicalTensorMapping::resolve(&mut body).expect("map");
                assert_eq!(
                    Some(delta(body.charges().usage(), after_registry)),
                    goldens.load_phase(case, "Mapping"),
                    "{case}: Mapping"
                );
                line.push_str(&format!(
                    " map=Ok({})",
                    body.resolved().expect("resolved").len()
                ));
                // A Graph-purpose body alone never completes as fact-only (L09 for every case).
                assert!(
                    matches!(body.into_outcome(), ModelLoadOutcome::Interrupted(_)),
                    "{case}"
                );
            }
        }
        actual.push_str(&line);
        actual.push('\n');
    }
    actual.push_str(&format!(
        "identity h05_case_sensitive_names: CanonicalTensorName::new(\"W\")={:?}\n",
        CanonicalTensorName::new("W").map(|_| ())
    ));
    let expected =
        std::fs::read_to_string(onnx_dir().join("expected-graph-path.txt")).expect("expected");
    assert_eq!(actual, expected);
}

// ---- lifecycle (corpus 4.6: L01, L03, L09, L10) --------------------------------------------------------

/// L01: the registry on an `ArtifactOnly` body is the wrong purpose, with no charge.
#[test]
fn l01_registry_on_an_artifact_only_body_is_the_wrong_purpose() {
    let bytes = CaseBytes::case("h01_initializer_only");
    let mut body = ModelLoadBody::prepare(
        bytes.converted(),
        ModelLoadPurpose::ArtifactOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        TensorRegistry::of(&mut body),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Registry,
            violation: LoadProtocolViolation::WrongPurpose
        })
    );
    assert_eq!(body.charges().usage(), ConstructionCharge::default());
    assert!(body.registry().is_none());
}

/// L03: the registry before artifact and bind on a Graph body is a stage mismatch, with no
/// charge.
#[test]
fn l03_registry_before_artifact_and_bind_is_a_stage_mismatch() {
    let bytes = CaseBytes::case("h01_initializer_only");
    let mut body = graph_body("h01_initializer_only", bytes.converted(), DEFAULT);
    assert_eq!(
        TensorRegistry::of(&mut body),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Registry,
            violation: LoadProtocolViolation::StageMismatch
        })
    );
    assert_eq!(body.charges().usage(), ConstructionCharge::default());
}

/// L09: a Graph body run through `map` is Interrupted as a fact-only outcome, never
/// `MappingComplete`, with Artifact + Bind + Registry + Mapping usage `(20,164,306,2)`.
#[test]
fn l09_a_graph_body_through_map_is_never_a_fact_only_complete() {
    let bytes = CaseBytes::case("h01_initializer_only");
    let mut body = graph_body("h01_initializer_only", bytes.converted(), DEFAULT);
    ArtifactStage::of(&mut body)
        .and_then(ArtifactStage::bind)
        .and_then(ManifestStage::registry)
        .and_then(RegistryStage::map)
        .expect("the common phases return");
    assert_eq!(body.charges().usage(), charge(20, 164, 306, 2));
    let source = address(body.source());
    let outcome = body.into_outcome();
    assert!(matches!(outcome, ModelLoadOutcome::Interrupted(_)));
    assert_eq!(address(outcome.body().source()), source);
    assert!(outcome.body().resolved().is_some());
}

/// A builder that records whether the build stage ever called it.
struct RecordingBuilder<'s> {
    source: PhantomData<&'s ()>,
}

const fn recording<'s>() -> RecordingBuilder<'s> {
    RecordingBuilder {
        source: PhantomData,
    }
}

/// What the recording builder keeps.
#[derive(Default)]
struct Recorded {
    called: bool,
    metadata: Option<usize>,
}

impl<'s> ModelGraphBuilder for RecordingBuilder<'s> {
    type Source = OnnxSourceConstruction<'s>;
    type Partial = Recorded;
    type Graph = usize;
    type Refusal = ();

    fn build(
        &mut self,
        input: ModelGraphBuildInput<'_, OnnxSourceConstruction<'s>>,
        target: &mut ModelGraphBuildTarget<'_, Recorded, usize, ()>,
    ) -> Result<(), ModelLoadInterrupted> {
        target.partial().called = true;
        target.partial().metadata = Some(address(input.metadata()) as usize);
        target.deposit_result(input.metadata().len());
        Ok(())
    }
}

fn recording_construction<'s>(
    case: &str,
    bytes: &'s CaseBytes,
    limits: ConstructionCharge,
) -> ModelGraphConstruction<RecordingBuilder<'s>> {
    let source = bytes.converted();
    let component = frozen_component(&source);
    ModelGraphConstruction::prepare(
        source,
        component,
        ModelMappingInput::Explicit(frozen_mapping(case)),
        Vec::new(),
        recording(),
        Recorded::default(),
        ModelLoadBudget::new(limits),
    )
}

/// L10 (N-1, D6; r3-n2 wording): h09 under the Graph purpose stops at Bind with the original
/// refusal and usage `(3,38,61,0)`; Registry, Mapping and Build stay Unentered; a following
/// `registry()` call (and the build) returns `Refused { Bind }` again, the same refusal
/// reference, with unchanged usage; the outcome is Interrupted with the whole owner; the builder is
/// never called, so no association record exists.
#[test]
fn l10_external_data_stops_at_bind_and_every_later_stage_is_fenced() {
    let bytes = CaseBytes::case("h09_external_sidecar");
    let mut construction = recording_construction("h09_external_sidecar", &bytes, DEFAULT);
    let stage = ArtifactStage::of(construction.stage_body()).expect("the artifact phase returns");
    let stopped = stage.bind().map(|_| ());
    let bind = ModelLoadInterrupted::Refused {
        phase: ConstructionPhase::Bind,
    };
    assert_eq!(stopped, Err(bind));
    let body = construction.body();
    assert_eq!(
        refusal(body),
        Some(&ModelRuntimeRefusal::SourceGeometryInvalid(
            "multiple artifacts require owner-authenticated association"
        ))
    );
    let first = address(refusal(body).expect("refusal"));
    assert_eq!(body.charges().usage(), ARTIFACT_AND_BIND);
    assert_eq!(body.step(ModelLoadStep::Bind), ModelLoadPhaseState::Entered);
    for step in [
        ModelLoadStep::Registry,
        ModelLoadStep::Resolve,
        ModelLoadStep::Build,
    ] {
        assert_eq!(body.step(step), ModelLoadPhaseState::Unentered, "{step:?}");
    }

    assert_eq!(TensorRegistry::of(construction.stage_body()), Err(bind));
    assert_eq!(MappedStage::build(&mut construction), Err(bind));
    let body = construction.body();
    assert_eq!(address(refusal(body).expect("refusal")), first);
    assert_eq!(body.charges().usage(), ARTIFACT_AND_BIND);
    assert!(body.registry().is_none());
    assert!(!construction.partial().called);

    let source = address(construction.source());
    let outcome = construction.into_outcome();
    let ModelGraphOutcome::Interrupted(retained) = outcome else {
        panic!("Interrupted");
    };
    let construction = retained.construction();
    assert_eq!(address(construction.source()), source);
    assert!(construction.result().is_none());
    assert!(!construction.partial().called);
    match construction.cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Refusal(refused))) => {
            assert_eq!(address(refused), first);
        }
        other => panic!("bind refusal, found {other:?}"),
    }
}

// ---- the Bind-refusal pair (r3-n1) -------------------------------------------------------------------

/// h01 with a component the source does not match: each original bind refusal is deposited with
/// `Refused { Bind }` at usage `(3,38,61,0)` — the `BindChecks` reservation is sized for the
/// largest owned diagnostic and is not exceeded.
#[test]
fn r3n1_bind_refusals_keep_their_original_types_at_the_bind_frontier() {
    let bytes = CaseBytes::case("h01_initializer_only");
    let held = bytes.converted();
    let source = completed(&held);
    let original = frozen_component(&held);
    let digest = *source.artifact_hash().digest();
    let other_domain = ContentHash::new(SchemaId::new("onnx-artifact", 2).expect("schema"), digest);
    let other_digest = ContentHash::new(
        source.artifact_hash().domain().clone(),
        [digest[0] ^ 0xff; 32],
    );
    let other_format = WeightArtifactFormat::Vendor {
        vendor: SemanticName::new("onnx").expect("name"),
        format: SemanticName::new("protobuf").expect("name"),
        version: 12,
    };
    assert_ne!(&other_format, source.format());
    let cases: [(ContentHash, WeightArtifactFormat, ModelRuntimeRefusal); 3] = [
        (
            other_domain,
            original.format().clone(),
            ModelRuntimeRefusal::Core(CoreError::HashDomainMismatch {
                expected: source.artifact_hash().domain().clone(),
                found: SchemaId::new("onnx-artifact", 2).expect("schema"),
            }),
        ),
        (
            original.artifact_hash().clone(),
            other_format,
            ModelRuntimeRefusal::ComponentContractViolated {
                component: String::from("b1-onnx/v1"),
                check: ComponentCheck::ArtifactFormat,
            },
        ),
        (
            other_digest,
            original.format().clone(),
            ModelRuntimeRefusal::ComponentContractViolated {
                component: String::from("b1-onnx/v1"),
                check: ComponentCheck::ArtifactHash,
            },
        ),
    ];
    for (hash, format, expected) in cases {
        let component = ModelComponentRef::new(
            ComponentId::parse("b1-onnx", 1).expect("component"),
            ComponentKind::Target,
            hash,
            1,
            format,
        );
        let mut body = ModelLoadBody::prepare(
            bytes.converted(),
            ModelLoadPurpose::Graph {
                component,
                mapping: ModelMappingInput::Explicit(frozen_mapping("h01_initializer_only")),
                state_schema: Vec::new(),
            },
            ModelLoadBudget::new(DEFAULT),
        );
        let stopped = ArtifactStage::of(&mut body)
            .and_then(ArtifactStage::bind)
            .map(|_| ());
        assert_eq!(
            stopped,
            Err(ModelLoadInterrupted::Refused {
                phase: ConstructionPhase::Bind
            })
        );
        assert_eq!(refusal(&body), Some(&expected));
        assert_eq!(body.charges().usage(), ARTIFACT_AND_BIND);
    }
}

// ---- B15 and O02 (h01) ----------------------------------------------------------------------------

/// B15: one unit short at `RegistryFinish` keeps the registry maps, the owned names and indices
/// and the sidecar tables, and is not `RegistryComplete`; O02: with the defaults it completes.
#[test]
fn b15_registry_one_short_at_the_end_and_o02_complete() {
    let bytes = CaseBytes::case("h01_initializer_only");
    let mut body = ModelLoadBody::prepare(
        bytes.converted(),
        ModelLoadPurpose::RegistryOnly,
        ModelLoadBudget::new(ConstructionCharge {
            work: 191,
            ..DEFAULT
        }),
    );
    assert_eq!(
        TensorRegistry::of(&mut body),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(
        body.charges().cause(),
        Some(&ConstructionChargeRefusal::LimitExceeded {
            site: site(
                ConstructionPhase::Registry,
                ConstructionChargeEvent::RegistryFinish,
                0
            ),
            category: ConstructionChargeCategory::Work,
            used: 178,
            requested: 14,
            limit: 191,
        })
    );
    let progress = body.registry_progress();
    assert_eq!(progress.tensors().len(), 1);
    assert_eq!(progress.names(), ["w"]);
    assert_eq!(progress.indices().get("w"), Some(&0));
    assert_eq!(progress.dependencies(), [0]);
    assert_eq!(progress.users().len(), 1);
    assert_eq!(progress.visited(), 1);
    assert!(body.registry().is_none());
    assert!(matches!(
        body.into_outcome(),
        ModelLoadOutcome::Interrupted(_)
    ));

    let mut body = ModelLoadBody::prepare(
        bytes.converted(),
        ModelLoadPurpose::RegistryOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    TensorRegistry::of(&mut body).expect("completes");
    assert_eq!(body.charges().usage(), charge(12, 86, 192, 1));
    assert!(matches!(
        body.into_outcome(),
        ModelLoadOutcome::RegistryComplete(_)
    ));
}

// ---- PP08 (h13) -------------------------------------------------------------------------------------

/// PP08 (n-12): inside the builder, `input.metadata()` is the source's original
/// `ArtifactMetadata`, not the registry's historical clone; for h13 the two are equal in value
/// and different in address.
#[test]
fn pp08_the_builder_borrows_the_original_metadata_of_h13() {
    let case = "h13_metadata_and_chain";
    let goldens = Goldens::load();
    let bytes = CaseBytes::case(case);
    let mut construction = recording_construction(case, &bytes, DEFAULT);
    ArtifactStage::of(construction.stage_body())
        .and_then(ArtifactStage::bind)
        .and_then(ManifestStage::registry)
        .and_then(RegistryStage::map)
        .expect("the common phases return");
    let common = ["Artifact", "Bind", "Registry", "Mapping"]
        .into_iter()
        .map(|phase| goldens.load_phase(case, phase).expect("phase golden"))
        .fold(ConstructionCharge::default(), b1_support::sum);
    assert_eq!(construction.body().charges().usage(), common);
    MappedStage::build(&mut construction).expect("the recording builder completes");
    let original = construction
        .source()
        .declaration()
        .expect("declaration")
        .metadata();
    let registry = construction.body().registry().expect("registry").metadata();
    assert_eq!(original.len(), 2);
    assert_eq!(original, registry);
    assert_eq!(
        construction.partial().metadata,
        Some(address(original) as usize)
    );
    assert_ne!(address(original), address(registry));
    let ModelGraphOutcome::Complete(retained) = construction.into_outcome() else {
        panic!("Complete");
    };
    assert_eq!(retained.construction().result(), Some(&2));
}

// =================================================================================================
// The ONNX association lane: the association builder, the retained source construction and the
// controls the packet assigns to it.
// =================================================================================================

type Associating<'s> = ModelGraphConstruction<OnnxAssociationBuilder<'s>>;

/// The frozen Graph-purpose construction of one case with the B1 ONNX association builder and the
/// given lender (corpus.md section 5.5).
fn associating<'s>(case: &str, bytes: &'s CaseBytes, budget: ModelLoadBudget) -> Associating<'s> {
    let source = bytes.converted();
    let component = frozen_component(&source);
    ModelGraphConstruction::prepare(
        source,
        component,
        ModelMappingInput::Explicit(frozen_mapping(case)),
        Vec::new(),
        OnnxAssociationBuilder::new(),
        OnnxAssociationPartial::new(),
        budget,
    )
}

/// Artifact, Bind, Registry and Mapping on the construction's own body; returns the usage at the
/// end of the common phases.
fn common_phases(construction: &mut Associating<'_>) -> ConstructionCharge {
    ArtifactStage::of(construction.stage_body())
        .and_then(ArtifactStage::bind)
        .and_then(ManifestStage::registry)
        .and_then(RegistryStage::map)
        .expect("the common phases return");
    construction.body().charges().usage()
}

fn producer_text(producer: OnnxProducer) -> String {
    match producer {
        OnnxProducer::Request { input } => format!("request {input}"),
        OnnxProducer::RequestWithDefault { input } => format!("request-with-default {input}"),
        OnnxProducer::Initializer { initializer } => format!("initializer {initializer}"),
        OnnxProducer::NodeOutput { node, slot } => format!("node {node} slot {slot}"),
    }
}

/// The records in the grammar of `expected-associations.txt`.
fn record_lines(associations: &OnnxSourceAssociations<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    for value in associations.values() {
        let role = match value.role() {
            OnnxValueRole::Request { input } => format!("request {input}"),
            OnnxValueRole::RequestWithDefault {
                input, initializer, ..
            } => format!("request-with-default {input} initializer {initializer}"),
            OnnxValueRole::Initializer { initializer } => format!("initializer {initializer}"),
        };
        lines.push(format!("value {} = {role}", value.name()));
    }
    for (index, node) in associations.nodes().iter().enumerate() {
        let inputs: Vec<String> = node
            .inputs()
            .iter()
            .map(|slot| match slot {
                OnnxInputSlot::Omitted => String::from("<omitted>"),
                OnnxInputSlot::Bound { name, producer } => {
                    format!("{name} <- {}", producer_text(*producer))
                }
            })
            .collect();
        let outputs: Vec<String> = node
            .outputs()
            .iter()
            .map(|slot| match slot {
                OnnxOutputSlot::Omitted => String::from("<omitted>"),
                OnnxOutputSlot::Produced { name } => (*name).to_owned(),
            })
            .collect();
        lines.push(format!(
            "node {index} {} in [{}] out [{}] pending {:?}",
            node.op_type(),
            inputs.join(", "),
            outputs.join(", "),
            node.coverage()
        ));
    }
    for output in associations.outputs() {
        lines.push(format!(
            "output {} <- {}",
            output.name(),
            producer_text(output.producer())
        ));
    }
    lines
}

/// Nodes of one graph, including every graph-valued attribute below it.
fn graph_nodes(graph: &GraphDocument<'_>) -> usize {
    graph.nodes().len() + nested_nodes(graph)
}

/// Nodes of every graph-valued attribute of the graph's own nodes, recursively.
fn nested_nodes(graph: &GraphDocument<'_>) -> usize {
    graph
        .nodes()
        .iter()
        .flat_map(|node| node.attributes())
        .flat_map(|attribute| attribute.graphs())
        .map(graph_nodes)
        .sum()
}

/// Every name the records hold.
fn record_names<'s>(associations: &OnnxSourceAssociations<'s>) -> Vec<&'s str> {
    let mut names = Vec::new();
    for value in associations.values() {
        names.push(value.name());
        if let OnnxValueRole::RequestWithDefault { default_name, .. } = value.role() {
            names.push(default_name);
        }
    }
    for node in associations.nodes() {
        names.push(node.op_type());
        for slot in node.inputs() {
            if let OnnxInputSlot::Bound { name, .. } = slot {
                names.push(name);
            }
        }
        for slot in node.outputs() {
            if let OnnxOutputSlot::Produced { name } = slot {
                names.push(name);
            }
        }
    }
    for output in associations.outputs() {
        names.push(output.name());
    }
    names
}

/// The blocks of `expected-associations.txt`, by case, without the comment header.
fn expected_association_blocks() -> Vec<(String, Vec<String>)> {
    let text = std::fs::read_to_string(onnx_dir().join("expected-associations.txt"))
        .expect("expected associations");
    let mut blocks: Vec<(String, Vec<String>)> = Vec::new();
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        if let Some(case) = line.strip_prefix("case ") {
            blocks.push((case.to_owned(), Vec::new()));
        } else if let Some((_, lines)) = blocks.last_mut() {
            lines.push(line.to_owned());
        }
    }
    blocks
}

/// O04 (ONNX part) and the SourceAssociations goldens: every one of the 47 single-artifact healthy
/// cases completes under the Graph purpose with the frozen inputs and default limits, with the
/// records of `expected-associations.txt`, the `SourceAssociations` charge of its block, and the
/// whole-load usage and phase breakdown of the charge goldens. h17 and h18 hold no record for a
/// branch or function-body node, and every node keeps the reader's original pending obligation.
/// PP02 for every case: every recorded name is a slice of the caller's primary allocation. h09
/// stops at Bind (L10, D6) and no record exists. The function-local report on the retained
/// document of each of the three cases with a model-local function is the reader's unchanged one
/// (five checked, six pending dimensions).
#[test]
fn o04_every_healthy_case_completes_with_its_association_goldens() {
    let goldens = Goldens::load();
    let mut completed_cases = 0;
    let mut stopped_cases = 0;
    let mut function_reports = 0;
    for (case, expected) in expected_association_blocks() {
        let bytes = CaseBytes::case(&case);
        let mut construction = associating(&case, &bytes, ModelLoadBudget::new(DEFAULT));
        if let Some(stop) = expected
            .first()
            .and_then(|line| line.strip_prefix("stops-at-bind "))
        {
            assert_eq!(expected.len(), 1, "{case}");
            let bind = ModelLoadInterrupted::Refused {
                phase: ConstructionPhase::Bind,
            };
            let stopped = ArtifactStage::of(construction.stage_body())
                .and_then(ArtifactStage::bind)
                .map(|_| ());
            assert_eq!(stopped, Err(bind), "{case}");
            assert_eq!(
                format!("{:?}", refusal(construction.body()).expect("refusal")),
                stop,
                "{case}"
            );
            assert_eq!(MappedStage::build(&mut construction), Err(bind), "{case}");
            assert_eq!(
                construction.body().charges().usage(),
                goldens.load_total(&case),
                "{case}"
            );
            assert_eq!(construction.partial().site(), None, "{case}");
            assert!(construction.partial().initializers().is_empty(), "{case}");
            assert!(construction.result().is_none(), "{case}");
            assert!(
                matches!(
                    construction.into_outcome(),
                    ModelGraphOutcome::Interrupted(_)
                ),
                "{case}"
            );
            stopped_cases += 1;
            continue;
        }
        let before = common_phases(&mut construction);
        MappedStage::build(&mut construction).unwrap_or_else(|stop| panic!("{case}: {stop:?}"));
        let usage = construction.body().charges().usage();
        let phase = delta(usage, before);
        assert_eq!(usage, goldens.load_total(&case), "{case}");
        assert_eq!(
            Some(phase),
            goldens.load_phase(&case, "SourceAssociations"),
            "{case}"
        );
        let document = construction.source().document();
        let associations = construction.result().expect("the deposited associations");
        let mut actual = record_lines(associations);
        let nested = nested_nodes(document.graph());
        let functions: usize = document
            .functions()
            .iter()
            .map(|function| function.nodes().len())
            .sum();
        if nested > 0 || functions > 0 {
            actual.push(format!(
                "not-associated nested-graph-nodes={nested} function-body-nodes={functions}"
            ));
        }
        actual.push(format!(
            "charge objects={} text={} work={} shape={}",
            phase.objects, phase.text_bytes, phase.work, phase.shape_slots
        ));
        assert_eq!(actual, expected, "{case}");
        // One record per top-level node, none for a branch or function-body node, and every
        // node keeps the reader's original pending obligation.
        assert_eq!(
            associations.nodes().len(),
            document.graph().nodes().len(),
            "{case}"
        );
        assert!(
            associations
                .nodes()
                .iter()
                .all(|node| node.coverage() == OperatorCoverage::PendingSchemaLoweringAndBackend),
            "{case}"
        );
        // PP02: every recorded name is a slice of the caller's own primary bytes.
        let span = bytes.primary_span();
        for name in record_names(associations) {
            let start = name.as_ptr() as usize;
            assert!(
                span.contains(&start) && start + name.len() <= span.end,
                "{case}: {name}"
            );
        }
        if !document.functions().is_empty() {
            let report = validate_function_locals(document, &mut budget()).expect("the report");
            let FunctionLocalValidation::Checked(checks) = report else {
                panic!("{case}: a checked function-local report");
            };
            let dimensions = [
                checks.effective_identity(),
                checks.input_and_node_ssa(),
                checks.declared_output_uniqueness(),
                checks.parameter_representation(),
                checks.value_info_name_references(),
                checks.declared_output_resolution(),
                checks.nested_graph_context(),
                checks.attribute_reference_and_default_binding(),
                checks.operator_schema_and_import_compatibility(),
                checks.call_cycles_and_expansion(),
                checks.backend_execution(),
            ];
            assert_eq!(
                dimensions
                    .iter()
                    .filter(|dimension| **dimension == FunctionLogicalDimension::Checked)
                    .count(),
                5,
                "{case}"
            );
            assert_eq!(dimensions.len(), 11);
            function_reports += 1;
        }
        let source = address(construction.source());
        let ModelGraphOutcome::Complete(retained) = construction.into_outcome() else {
            panic!("{case}: Complete");
        };
        assert_eq!(address(retained.construction().source()), source, "{case}");
        assert_eq!(
            retained.construction().body().charges().usage(),
            usage,
            "{case}"
        );
        completed_cases += 1;
    }
    assert_eq!((completed_cases, stopped_cases), (47, 1));
    // h18, predecessor33/function_bad_operator_arity and predecessor33/function_unresolved_output.
    assert_eq!(function_reports, 3);
}

/// B11: h04 one unit of work short at the last event. `MappedStage::build` returns
/// `Budget { SourceAssociations }` at charge call 24 with the lender's `LimitExceeded` at
/// `(SourceAssociations, BindOutput, 0)`; the common phases stay Returned; the partial keeps the
/// initializer index, the value index and the complete node record, and no output record (the
/// refused event's operations did not run); the outcome is Interrupted with the same lender cause.
/// B12: with work 373 the same load completes at `(33,164,373,2)`.
#[test]
fn b11_b12_association_budget_one_short_and_exact() {
    let case = "h04_omitted_slots";
    let bytes = CaseBytes::case(case);
    let mut construction = associating(
        case,
        &bytes,
        ModelLoadBudget::new(ConstructionCharge {
            work: 372,
            ..DEFAULT
        }),
    );
    assert_eq!(common_phases(&mut construction), charge(20, 164, 306, 2));
    let stop = ModelLoadInterrupted::Budget {
        phase: ConstructionPhase::SourceAssociations,
    };
    assert_eq!(MappedStage::build(&mut construction), Err(stop));
    let body = construction.body();
    let cause = ConstructionChargeRefusal::LimitExceeded {
        site: site(
            ConstructionPhase::SourceAssociations,
            ConstructionChargeEvent::BindOutput,
            0,
        ),
        category: ConstructionChargeCategory::Work,
        used: 366,
        requested: 7,
        limit: 372,
    };
    assert_eq!(body.charges().cause(), Some(&cause));
    assert_eq!(body.charges().usage(), charge(32, 164, 366, 2));
    for step in [
        ModelLoadStep::Artifact,
        ModelLoadStep::Bind,
        ModelLoadStep::Registry,
        ModelLoadStep::Resolve,
    ] {
        assert_eq!(body.step(step), ModelLoadPhaseState::Returned, "{step:?}");
    }
    assert_eq!(
        body.step(ModelLoadStep::Build),
        ModelLoadPhaseState::Entered
    );
    let partial = construction.partial();
    assert_eq!(
        partial.site(),
        Some(site(
            ConstructionPhase::SourceAssociations,
            ConstructionChargeEvent::BindOutput,
            0
        ))
    );
    assert_eq!(partial.initializers().get("w"), Some(&0));
    assert_eq!(partial.value_index().len(), 3);
    assert_eq!(
        partial.value_index().get("y"),
        Some(&OnnxProducer::NodeOutput { node: 0, slot: 0 })
    );
    assert_eq!(partial.values().len(), 2);
    assert_eq!(partial.nodes().len(), 1);
    let node = &partial.nodes()[0];
    assert_eq!(node.inputs().len(), 3);
    assert_eq!(node.inputs()[1], OnnxInputSlot::Omitted);
    assert_eq!(node.outputs().len(), 2);
    assert!(partial.outputs().is_empty());
    assert!(construction.result().is_none());
    // A second build is fenced by the stored first cause and changes nothing.
    assert_eq!(MappedStage::build(&mut construction), Err(stop));
    assert_eq!(
        construction.body().charges().usage(),
        charge(32, 164, 366, 2)
    );
    let lender = address(construction.body().charges().cause().expect("cause"));
    let ModelGraphOutcome::Interrupted(retained) = construction.into_outcome() else {
        panic!("Interrupted");
    };
    match retained.construction().cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Budget(held))) => {
            assert_eq!(held, &cause);
            assert_eq!(address(held), lender);
        }
        other => panic!("the lender's cause, found {other:?}"),
    }

    let mut construction = associating(
        case,
        &bytes,
        ModelLoadBudget::new(ConstructionCharge {
            work: 373,
            ..DEFAULT
        }),
    );
    common_phases(&mut construction);
    MappedStage::build(&mut construction).expect("the exact limit completes");
    assert_eq!(
        construction.body().charges().usage(),
        charge(33, 164, 373, 2)
    );
    assert!(construction.partial().values().is_empty());
    assert_eq!(construction.partial().value_index().len(), 3);
    assert!(matches!(
        construction.into_outcome(),
        ModelGraphOutcome::Complete(_)
    ));
}

/// X06: a panic injected at `(SourceAssociations, BindOutput, 0)` (whole-load charge call 24)
/// escapes the builder into `MappedStage::build`'s guard: marker `Panic { Build }`, the payload
/// allocation the lender raised is the one the body holds (address check, no downcast), usage
/// `(32,164,366,2)`, the common phases Returned with their children, the partial with the
/// initializer index, the value index and the node record, and no lender cause.
#[test]
fn x06_association_panic_keeps_the_payload_and_the_partial() {
    let case = "h04_omitted_slots";
    let bytes = CaseBytes::case(case);
    let mut construction = associating(
        case,
        &bytes,
        ModelLoadBudget::panicking_at(
            DEFAULT,
            site(
                ConstructionPhase::SourceAssociations,
                ConstructionChargeEvent::BindOutput,
                0,
            ),
            1,
            0x0006,
        ),
    );
    common_phases(&mut construction);
    let stop = ModelLoadInterrupted::Panic {
        phase: ConstructionPhase::Build,
    };
    assert_eq!(MappedStage::build(&mut construction), Err(stop));
    let body = construction.body();
    assert_eq!(body.interruption(), Some(stop));
    assert_eq!(body.charges().usage(), charge(32, 164, 366, 2));
    assert_eq!(body.charges().cause(), None);
    let raised = body.charges().raised_payload_address();
    assert!(raised.is_some());
    match body.cause() {
        Some(ModelLoadCauseView::Panic(payload)) => assert_eq!(Some(payload.address()), raised),
        other => panic!("the raw payload, found {other:?}"),
    }
    assert!(body.registry().is_some());
    assert!(body.resolved().is_some());
    let partial = construction.partial();
    assert_eq!(partial.initializers().len(), 1);
    assert_eq!(partial.value_index().len(), 3);
    assert_eq!(partial.nodes().len(), 1);
    assert!(partial.outputs().is_empty());
    let ModelGraphOutcome::Interrupted(retained) = construction.into_outcome() else {
        panic!("Interrupted");
    };
    match retained.construction().cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Panic(payload))) => {
            assert_eq!(Some(payload.address()), raised);
        }
        other => panic!("the raw payload, found {other:?}"),
    }
}

/// The component a Graph purpose declares for a document whose conversion never completed: its
/// own primary hash and format, built from the document alone.
fn document_component(document: &ModelDocument<'_>) -> ModelComponentRef {
    ModelComponentRef::new(
        ComponentId::parse("b1-onnx", 1).expect("component"),
        ComponentKind::Target,
        ContentHash::new(
            SchemaId::new("onnx-artifact", 1).expect("schema"),
            document.sha256(),
        ),
        1,
        WeightArtifactFormat::Vendor {
            vendor: SemanticName::new("onnx").expect("name"),
            format: SemanticName::new("protobuf").expect("name"),
            version: u32::try_from(document.ir_version()).expect("ir"),
        },
    )
}

/// L02, L02b and the sparse pending case of corpus 5.3 (r06, r07, r12): the converter's refusal
/// stays in the source construction with the conversion progress; a second conversion is fenced
/// and keeps the same first cause; under the Graph purpose `ArtifactStage::of` returns `Source`,
/// the body's cause view is the construction's own refusal (PP03), nothing is charged and the
/// Artifact phase stays Unentered.
#[test]
fn l02_converter_refusal_stays_in_the_source_construction() {
    // The converter's own counters at each refusal (charge table section 7), computed from the
    // bytes: r06/r07 — visitor graph, tensor and node (3), the primary fact (1, text 10 for
    // `model.onnx`), the dense initializer's object (1), then the unresolved-payload test refuses
    // before the tensor helper charges anything; r12 — visitor graph, sparse, values, indices and
    // node (5), the primary fact (1, text 10), then the validation-pending test refuses before
    // the sparse `objects(3)`.
    for (case, expected, step, part, name, usage) in [
        (
            "r06_missing_external_sidecar",
            "ONNX unresolved external payload",
            OnnxConversionStep::DenseInitializer(0),
            OnnxTensorPart::Dense,
            "w",
            (5, 10, 0, 0),
        ),
        (
            "r07_external_self_reference",
            "ONNX unresolved external payload",
            OnnxConversionStep::DenseInitializer(0),
            OnnxTensorPart::Dense,
            "w",
            (5, 10, 0, 0),
        ),
        (
            "r12_sparse_scalar_pending",
            "ONNX sparse validation pending",
            OnnxConversionStep::SparseInitializer(0),
            OnnxTensorPart::SparseValues,
            "s",
            (6, 10, 0, 0),
        ),
    ] {
        let bytes = CaseBytes::case(case);
        let mut construction = OnnxSourceConstruction::holding(bytes.document());
        assert_eq!(
            OnnxWeightSource::of(&mut construction),
            Err(ModelLoadInterrupted::Source),
            "{case}"
        );
        assert_eq!(
            source_refusal(&construction),
            &ModelRuntimeRefusal::SourceGeometryInvalid(expected),
            "{case}"
        );
        let first = address(source_refusal(&construction));
        assert_eq!(construction.conversion(), ModelLoadPhaseState::Entered);
        assert!(construction.completed().is_none());
        assert!(construction.declaration().is_none());
        let progress = construction.progress();
        assert_eq!(progress.conversion_usage(), usage, "{case}");
        assert_eq!(progress.step(), step, "{case}");
        assert!(progress.resources().is_empty(), "{case}");
        assert_eq!(progress.artifacts().len(), 1, "{case}: the primary fact");
        assert!(progress.tensors().is_empty(), "{case}");
        assert_eq!(progress.current().part(), Some(part), "{case}");
        let current = progress.current().name().expect("the current tensor name");
        assert_eq!(current, name, "{case}");
        assert!(bytes.primary_span().contains(&(current.as_ptr() as usize)));
        // The first cause is sticky: a second conversion changes nothing — neither the stored
        // refusal (its value, not only its slot) nor the progress.
        assert_eq!(
            OnnxWeightSource::of(&mut construction),
            Err(ModelLoadInterrupted::Source)
        );
        assert_eq!(address(source_refusal(&construction)), first, "{case}");
        assert_eq!(
            source_refusal(&construction),
            &ModelRuntimeRefusal::SourceGeometryInvalid(expected),
            "{case}"
        );
        assert_eq!(construction.progress().step(), step, "{case}");
        assert_eq!(construction.progress().conversion_usage(), usage, "{case}");

        let component = document_component(construction.document());
        let mut graph: Associating<'_> = ModelGraphConstruction::prepare(
            construction,
            component,
            ModelMappingInput::Explicit(CanonicalTensorMapping::new()),
            Vec::new(),
            OnnxAssociationBuilder::new(),
            OnnxAssociationPartial::new(),
            ModelLoadBudget::new(DEFAULT),
        );
        assert_eq!(
            ArtifactStage::of(graph.stage_body()).map(|_| ()),
            Err(ModelLoadInterrupted::Source),
            "{case}"
        );
        let body = graph.body();
        assert_eq!(body.interruption(), Some(ModelLoadInterrupted::Source));
        assert_eq!(body.charges().usage(), ConstructionCharge::default());
        assert_eq!(
            body.step(ModelLoadStep::Artifact),
            ModelLoadPhaseState::Unentered
        );
        // PP03: the body's Source view and the construction's own cause are one reference, and
        // the move into the body kept its address.
        match body.cause() {
            Some(ModelLoadCauseView::Source(ModelLoadSourceCauseView::Refusal(held))) => {
                assert_eq!(held, &ModelRuntimeRefusal::SourceGeometryInvalid(expected));
                assert_eq!(address(held), first, "{case}");
                assert_eq!(address(held), address(source_refusal(graph.source())));
            }
            other => panic!("{case}: the source cause, found {other:?}"),
        }
        assert!(matches!(
            graph.into_outcome(),
            ModelGraphOutcome::Interrupted(_)
        ));
    }
}

/// L02c: a construction that holds its document but was never converted is a missing source child
/// with no source cause: `ArtifactStage::of` deposits `LoadProtocol { SourceIncomplete }`.
#[test]
fn l02c_an_unconverted_construction_is_an_incomplete_source() {
    let bytes = CaseBytes::case("h01_initializer_only");
    let construction = OnnxSourceConstruction::holding(bytes.document());
    assert_eq!(construction.conversion(), ModelLoadPhaseState::Unentered);
    assert!(construction.cause().is_none());
    let component = document_component(construction.document());
    let mut body = ModelLoadBody::prepare(
        construction,
        ModelLoadPurpose::Graph {
            component,
            mapping: ModelMappingInput::Explicit(frozen_mapping("h01_initializer_only")),
            state_schema: Vec::new(),
        },
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        ArtifactStage::of(&mut body).map(|_| ()),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Artifact
        })
    );
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Artifact,
            violation: LoadProtocolViolation::SourceIncomplete
        })
    );
    assert_eq!(body.charges().usage(), ConstructionCharge::default());
}

/// A converted construction refuses a second conversion: the completed child stays where it is,
/// the construction now holds the reentry refusal and no longer lends a declaration, and a load
/// body on it stops before the Artifact phase with the source's cause.
#[test]
fn a_second_conversion_is_fenced_and_keeps_the_completed_child() {
    let bytes = CaseBytes::case("h01_initializer_only");
    let mut construction = bytes.converted();
    let child = address(completed(&construction));
    assert_eq!(construction.conversion(), ModelLoadPhaseState::Returned);
    assert_eq!(construction.progress().step(), OnnxConversionStep::Complete);
    // The converter's own counters after the whole h01 conversion: visitor graph, tensor and node
    // (3), the primary fact (1, text 10), the dense initializer (1; text 1 for `w`, shape 1, work
    // 4 for its four wire fields, text 4 + 5 for `FLOAT`) and the artifact lengths (1).
    assert_eq!(construction.progress().conversion_usage(), (6, 20, 4, 1));
    assert_eq!(
        OnnxWeightSource::of(&mut construction),
        Err(ModelLoadInterrupted::Source)
    );
    assert_eq!(
        source_refusal(&construction),
        &ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Artifact,
            violation: LoadProtocolViolation::Reentry
        }
    );
    assert_eq!(address(completed(&construction)), child);
    assert!(construction.declaration().is_none());
    let mut body = ModelLoadBody::prepare(
        construction,
        ModelLoadPurpose::ArtifactOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        ArtifactStage::of(&mut body).map(|_| ()),
        Err(ModelLoadInterrupted::Source)
    );
    assert_eq!(body.charges().usage(), ConstructionCharge::default());
}

/// PP01: the construction's document keeps the caller's primary allocation — the same pointer
/// and length — after `holding`, after conversion, through the load and through the outcome, and
/// h09's sidecar stays the caller's own sidecar allocation. PP02 (h03): the request and its
/// default are recorded at their own wire positions: the input's name slice and the initializer's
/// name slice.
#[test]
fn pp01_pp02_the_document_and_every_name_stay_the_callers_bytes() {
    fn same_primary(document: &ModelDocument<'_>, bytes: &CaseBytes) {
        let length = bytes.primary.len() as u64;
        assert_eq!(document.file_len(), length);
        assert_eq!(document.primary_range(&bytes.primary), Ok((0, length)));
    }
    let bytes = CaseBytes::case("h09_external_sidecar");
    let construction = bytes.converted();
    same_primary(construction.document(), &bytes);
    let (_, sidecar) = construction.document().artifacts()[0];
    assert_eq!(sidecar.as_ptr(), bytes.sidecars[0].1.as_ptr());
    assert_eq!(sidecar.len(), bytes.sidecars[0].1.len());

    let case = "h03_input_with_default";
    let bytes = CaseBytes::case(case);
    let mut construction = OnnxSourceConstruction::holding(bytes.document());
    same_primary(construction.document(), &bytes);
    OnnxWeightSource::of(&mut construction).expect("converts");
    same_primary(construction.document(), &bytes);
    let component = frozen_component(&construction);
    let mut construction: Associating<'_> = ModelGraphConstruction::prepare(
        construction,
        component,
        ModelMappingInput::Explicit(frozen_mapping(case)),
        Vec::new(),
        OnnxAssociationBuilder::new(),
        OnnxAssociationPartial::new(),
        ModelLoadBudget::new(DEFAULT),
    );
    common_phases(&mut construction);
    MappedStage::build(&mut construction).expect("h03 completes");
    let outcome = construction.into_outcome();
    let ModelGraphOutcome::Complete(retained) = &outcome else {
        panic!("Complete");
    };
    let construction = retained.construction();
    let document = construction.source().document();
    same_primary(document, &bytes);
    let values = construction.result().expect("associations").values();
    assert_eq!(values.len(), 1);
    let OnnxValueRole::RequestWithDefault {
        input: 0,
        initializer: 0,
        default_name,
    } = values[0].role()
    else {
        panic!("a request with a default");
    };
    let request = values[0].name();
    assert_eq!((request, default_name), ("x", "x"));
    assert_ne!(request.as_ptr(), default_name.as_ptr());
    assert_eq!(
        request.as_ptr(),
        document.graph().inputs()[0].name().as_ptr()
    );
    assert_eq!(
        Some(default_name.as_ptr()),
        document.graph().initializers()[0].name().map(str::as_ptr)
    );
    for name in [request, default_name] {
        assert!(bytes.primary_span().contains(&(name.as_ptr() as usize)));
    }
}
