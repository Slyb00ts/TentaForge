// =============================================================================
// File: b1_sources.rs
// Description: The ONNX B1 common model-runtime lane on the declaration-source corpus: registry
//              and mapping goldens and frontiers, budget-against-semantics pairs, panic injection,
//              lifecycle fences, outcomes, builder destinations, lifetime and pointer controls.
// Example: cargo test -p tenta-model-runtime --features fixture --test b1_sources
// =============================================================================
#![cfg(feature = "fixture")]

//! Every expectation here is from the accepted readiness packet
//! (`evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/`, revision 3): the `.decl`
//! fixtures and `charge-goldens.txt` are byte copies, and the controls are corpus.md section 4.
//! The tests drive only the public API: `ModelLoadBody`, `ModelGraphConstruction`, the stage
//! loans and the original registry and mapping functions, with the test-only
//! `ModelLoadBudget::panicking_at` lender.

mod b1_support;

use b1_support::{Goldens, charge, delta, fixture_dir, sum, verify_manifest};
use std::any::Any;
use std::cell::Cell;
use std::rc::Rc;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionChargeCategory, ConstructionChargeEvent,
    ConstructionChargeRefusal, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionCharges, ConstructionPhase, HighGraphConstruction, RetainedPanicView,
    ValidatedHighGraph,
};
use tenta_ir::{ElementType, HighNode, HighOperation, NodeId, TensorSpec, WeightEncoding};
use tenta_model_formats::QuantizationType;
use tenta_model_runtime::{
    ArtifactMetadata, ArtifactStage, CanonicalNameScheme, CanonicalTensorMapping,
    CanonicalTensorName, ComponentId, ComponentKind, LoadProtocolViolation, MappedStage,
    MetadataScalar, ModelComponentRef, ModelGraphBuildInput, ModelGraphBuildTarget,
    ModelGraphBuilder, ModelGraphCauseView, ModelGraphConstruction, ModelGraphOutcome,
    ModelLoadBody, ModelLoadBudget, ModelLoadCauseView, ModelLoadInterrupted, ModelLoadOutcome,
    ModelLoadPhaseState, ModelLoadPurpose, ModelLoadSource, ModelLoadStep, ModelMappingInput,
    ModelRuntimeRefusal, SidecarRole, SourceArtifactFact, SourceEncoding, SourcePayload,
    SourceRange, SourceSidecarBinding, SourceTensorDescriptor, TensorDimensionOrder,
    TensorRegistry, WeightArtifactFormat, WeightArtifactSource,
};
use tenta_quant::SemanticName;

/// SHA-256 of `tests/fixtures/b1-sources/MANIFEST.sha256`.
const SOURCES_MANIFEST_SHA256: &str =
    "ab1d18920feb92aacee354894a66461f8f41a06e7dae68de304c481a28712694";

const DEFAULT: ConstructionCharge = ConstructionBudget::DEFAULT_LIMITS;

// ---- the `.decl` declaration source -------------------------------------------------------------

/// A source built from a `.decl` fixture (corpus.md section 2.2). It stores its format and fact
/// table once, when it is built (decision D2).
#[derive(Clone, Debug)]
struct DeclaredSource {
    format: WeightArtifactFormat,
    hash: ContentHash,
    len: u64,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

impl WeightArtifactSource for DeclaredSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }
    fn artifact_hash(&self) -> &ContentHash {
        &self.hash
    }
    fn artifact_len(&self) -> u64 {
        self.len
    }
    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }
    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }
    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

/// One parsed `.decl` case.
struct Declaration {
    source: DeclaredSource,
    mapping: String,
    explicit: Vec<(String, String)>,
    expect_registry: String,
    expect_mapping: String,
}

impl Declaration {
    /// The case's mapping request, built before `prepare`.
    fn mapping_input(&self) -> ModelMappingInput {
        match self.mapping.as_str() {
            "derive-gguf" => ModelMappingInput::Derive(CanonicalNameScheme::GgufBlockNames),
            "derive-hf" => ModelMappingInput::Derive(CanonicalNameScheme::HuggingFaceModulePaths),
            "explicit" => {
                let mut mapping = CanonicalTensorMapping::new();
                for (canonical, source) in &self.explicit {
                    mapping
                        .map(
                            CanonicalTensorName::new(canonical).expect("canonical"),
                            source,
                        )
                        .expect("explicit mapping entry");
                }
                ModelMappingInput::Explicit(mapping)
            }
            other => panic!("mapping {other}"),
        }
    }
}

fn quantization(token: &str) -> QuantizationType {
    match token {
        "F32" => QuantizationType::F32,
        "F16" => QuantizationType::F16,
        "Q8_0" => QuantizationType::Q8_0,
        "Q8K" => QuantizationType::Q8K,
        "Q4K" => QuantizationType::Q4K,
        other => panic!("unknown GGUF quantization {other}"),
    }
}

fn sidecar_role(token: &str) -> SidecarRole {
    match token {
        "Scale" => SidecarRole::Scale,
        "Code" => SidecarRole::Code,
        "Bias" => SidecarRole::Bias,
        "ZeroPoint" => SidecarRole::ZeroPoint,
        "GlobalScale" => SidecarRole::GlobalScale,
        other => panic!("unknown sidecar role {other}"),
    }
}

/// `tensor <name|""> gguf:<Q> <dims> inner|outer <artifact>:<offset>:<length> [sidecar=...]`
fn declared_tensor(words: &[&str], name: String) -> SourceTensorDescriptor {
    let [_, _, encoding, dims, order, range, sidecars @ ..] = words else {
        panic!("tensor line: {words:?}");
    };
    let encoding = SourceEncoding::gguf(
        quantization(encoding.strip_prefix("gguf:").expect("gguf encoding")),
        3,
        tenta_model_formats::GgufByteOrder::Little,
    )
    .expect("gguf encoding");
    let dimensions: Vec<u64> = dims.split(',').map(|d| d.parse().expect("dim")).collect();
    let order = match *order {
        "inner" => TensorDimensionOrder::InnermostFirst,
        "outer" => TensorDimensionOrder::OutermostFirst,
        other => panic!("order {other}"),
    };
    let parts: Vec<u64> = range
        .split(':')
        .map(|v| v.parse().expect("range"))
        .collect();
    let range = SourceRange {
        artifact: u32::try_from(parts[0]).expect("artifact ordinal"),
        offset: parts[1],
        length: parts[2],
    };
    let payload = SourcePayload::contiguous(&encoding, &dimensions, order, range).expect("payload");
    let sidecars = sidecars
        .iter()
        .map(|word| {
            let fields: Vec<&str> = word
                .strip_prefix("sidecar=")
                .expect("sidecar=")
                .split(':')
                .collect();
            let (group_axis, group_size) = match fields.as_slice() {
                [_, _] => (None, None),
                [_, _, axis, size] => (
                    (*axis != "-").then(|| axis.parse().expect("axis")),
                    (*size != "-").then(|| size.parse().expect("size")),
                ),
                other => panic!("sidecar {other:?}"),
            };
            SourceSidecarBinding {
                role: sidecar_role(fields[0]),
                tensor_name: fields[1].to_owned(),
                group_axis,
                group_size,
                binding_semantic: None,
                parameters: None,
            }
        })
        .collect();
    SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, sidecars)
}

fn declaration(case: &str) -> Declaration {
    let text = std::fs::read_to_string(fixture_dir("b1-sources").join(format!("{case}.decl")))
        .expect("fixture");
    let mut format = WeightArtifactFormat::Gguf;
    let mut locators: Vec<(String, u64)> = Vec::new();
    let mut metadata = ArtifactMetadata::new();
    let mut tensors = Vec::new();
    let mut mapping = String::from("none");
    let mut explicit = Vec::new();
    let mut expect_registry = String::new();
    let mut expect_mapping = String::new();
    for line in text
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
    {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words[0] {
            "format" => {
                format = match words[1] {
                    "gguf" => WeightArtifactFormat::Gguf,
                    "safetensors" => WeightArtifactFormat::Safetensors,
                    other => panic!("format {other}"),
                }
            }
            "artifact" => locators.push((words[1].to_owned(), words[2].parse().expect("length"))),
            "metadata" => metadata
                .declare(words[1], MetadataScalar::Text(words[2].to_owned()))
                .expect("metadata"),
            "tensor" => {
                let name = if words[1] == "\"\"" {
                    String::new()
                } else {
                    words[1].to_owned()
                };
                tensors.push(declared_tensor(&words, name));
            }
            "repeat" => {
                let count: usize = words[1].parse().expect("count");
                for index in 0..count {
                    let name = words[3].replace("{i}", &index.to_string());
                    tensors.push(declared_tensor(&words[2..], name));
                }
            }
            "mapping" => mapping = words[1].to_owned(),
            "map" => explicit.push((words[1].to_owned(), words[2].to_owned())),
            "expect-registry" => expect_registry = words[1..].join(" "),
            "expect-mapping" => expect_mapping = words[1..].join(" "),
            other => panic!("unknown .decl line {other}"),
        }
    }
    let hash = ContentHash::new(
        SchemaId::new("declared-artifact", 1).expect("schema"),
        [0x11; 32],
    );
    let artifacts = locators
        .iter()
        .enumerate()
        .map(|(ordinal, (locator, length))| SourceArtifactFact {
            ordinal: u32::try_from(ordinal).expect("ordinal"),
            role: if ordinal == 0 { 0 } else { 7 },
            relative_locator: locator.clone(),
            archive_member: None,
            format: format.clone(),
            byte_length: *length,
            declared_hash: (ordinal == 0).then(|| hash.clone()),
            derivation: None,
        })
        .collect();
    Declaration {
        source: DeclaredSource {
            format,
            hash,
            len: locators.first().map_or(0, |(_, length)| *length),
            artifacts,
            metadata,
            tensors,
        },
        mapping,
        explicit,
        expect_registry,
        expect_mapping,
    }
}

const CASES: &[&str] = &[
    "f01-duplicate-after-progress",
    "f02-late-invalid-geometry",
    "f03-missing-sidecar",
    "f04-sidecar-cycle",
    "f05-incomplete-group",
    "f06-unnamed-binding",
    "f07-max-artifact-tensors",
    "f08-derive-unknown-name",
    "f09-two-names-one-canonical",
    "f10-mapping-hole",
    "f11-unclaimed-registry-name",
    "f12-intermediate-use",
    "f13-derive-malformed-gguf-name",
    "s01-registry-gguf-derive",
    "s02-sidecar-fan-in-explicit",
    "s03-registry-hf-derive",
];

// ---- small helpers ----------------------------------------------------------------------------

const fn site(
    phase: ConstructionPhase,
    event: ConstructionChargeEvent,
    item: u64,
) -> ConstructionChargeSite {
    ConstructionChargeSite::new(phase, event, item)
}

fn limits(work: u64) -> ConstructionCharge {
    ConstructionCharge { work, ..DEFAULT }
}

fn refusal<S: ModelLoadSource>(body: &ModelLoadBody<S>) -> Option<&ModelRuntimeRefusal> {
    match body.cause() {
        Some(ModelLoadCauseView::Refusal(refusal)) => Some(refusal),
        _ => None,
    }
}

fn budget_cause<S: ModelLoadSource>(body: &ModelLoadBody<S>) -> Option<&ConstructionChargeRefusal> {
    match body.cause() {
        Some(ModelLoadCauseView::Budget(cause)) => Some(cause),
        _ => None,
    }
}

fn panic_payload<S: ModelLoadSource>(body: &ModelLoadBody<S>) -> Option<RetainedPanicView<'_>> {
    match body.cause() {
        Some(ModelLoadCauseView::Panic(payload)) => Some(payload),
        _ => None,
    }
}

fn address<T: ?Sized>(value: &T) -> *const () {
    std::ptr::from_ref(value).cast::<()>()
}

fn registry_only<S: ModelLoadSource>(source: S, budget: ModelLoadBudget) -> ModelLoadBody<S> {
    let mut body = ModelLoadBody::prepare(source, ModelLoadPurpose::RegistryOnly, budget);
    let _ = TensorRegistry::of(&mut body);
    body
}

/// Registry, derive (when requested) and resolve on one `MappingOnly` body, up to the first stop.
fn mapping_only<S: ModelLoadSource>(
    source: S,
    mapping: ModelMappingInput,
    budget: ModelLoadBudget,
) -> ModelLoadBody<S> {
    let derive = matches!(mapping, ModelMappingInput::Derive(_));
    let mut body = ModelLoadBody::prepare(source, ModelLoadPurpose::MappingOnly(mapping), budget);
    let _ = TensorRegistry::of(&mut body)
        .and_then(|()| {
            if derive {
                CanonicalTensorMapping::derive(&mut body)
            } else {
                Ok(())
            }
        })
        .and_then(|()| CanonicalTensorMapping::resolve(&mut body));
    body
}

// ---- fixtures ----------------------------------------------------------------------------------

#[test]
fn the_declaration_fixture_copy_is_byte_identical_to_the_packet() {
    verify_manifest("b1-sources", SOURCES_MANIFEST_SHA256, 18);
}

// ---- goldens and frontiers (charge table 5.3, corpus 4.4) ---------------------------------------

/// Every `.decl` case: the `RegistryOnly` usage and outcome, then the `MappingOnly` usage and
/// outcome, against the observed original frontiers and the computed goldens.
#[test]
fn every_declaration_case_meets_its_registry_and_mapping_golden_and_frontier() {
    let goldens = Goldens::load();
    for case in CASES {
        let declared = declaration(case);
        let body = registry_only(declared.source.clone(), ModelLoadBudget::new(DEFAULT));
        assert_eq!(
            body.charges().usage(),
            goldens.registry(case),
            "{case}: RegistryOnly usage"
        );
        assert_eq!(body.charges().cause(), None, "{case}: no budget stop");
        let registry_line = match body.registry() {
            Some(registry) => format!("Ok({})", registry.len()),
            None => format!("{:?}", refusal(&body).expect("a typed refusal")),
        };
        assert_eq!(registry_line, declared.expect_registry, "{case}: registry");
        let complete = matches!(body.into_outcome(), ModelLoadOutcome::RegistryComplete(_));
        assert_eq!(
            complete,
            declared.expect_registry.starts_with("Ok("),
            "{case}"
        );

        if declared.expect_mapping == "-" {
            continue;
        }
        let body = mapping_only(
            declared.source.clone(),
            declared.mapping_input(),
            ModelLoadBudget::new(DEFAULT),
        );
        let mapping_golden = goldens.mapping(case).expect("mapping golden");
        assert_eq!(
            body.charges().usage(),
            sum(goldens.registry(case), mapping_golden),
            "{case}: MappingOnly usage"
        );
        let mapping_line = match body.resolved() {
            Some(resolved) => format!("Ok({})", resolved.len()),
            None => format!("{:?}", refusal(&body).expect("a typed refusal")),
        };
        assert_eq!(mapping_line, declared.expect_mapping, "{case}: mapping");
        let complete = matches!(body.into_outcome(), ModelLoadOutcome::MappingComplete(_));
        assert_eq!(
            complete,
            declared.expect_mapping.starts_with("Ok("),
            "{case}"
        );
    }
}

/// The recorded stop site of every failure case is the event whose operations refused
/// (corpus.md section 4.4); for f04 it is the last event before the free cycle test.
#[test]
fn every_failure_case_stops_at_its_frontier_site() {
    use ConstructionChargeEvent as Event;
    use ConstructionPhase::{Mapping, Registry};
    let frontiers: &[(&str, ConstructionChargeSite)] = &[
        (
            "f01-duplicate-after-progress",
            site(Registry, Event::RegisterTensor, 2),
        ),
        (
            "f02-late-invalid-geometry",
            site(Registry, Event::RegisterTensor, 2),
        ),
        (
            "f03-missing-sidecar",
            site(Registry, Event::SidecarEdges, 1),
        ),
        ("f04-sidecar-cycle", site(Registry, Event::ReadyInit, 0)),
        (
            "f05-incomplete-group",
            site(Registry, Event::SidecarEdges, 0),
        ),
        (
            "f06-unnamed-binding",
            site(Registry, Event::RegisterTensor, 1),
        ),
        (
            "f07-max-artifact-tensors",
            site(Registry, Event::RegistryStart, 0),
        ),
        (
            "f08-derive-unknown-name",
            site(Mapping, Event::DeriveEntry, 1),
        ),
        (
            "f09-two-names-one-canonical",
            site(Mapping, Event::DeriveEntry, 1),
        ),
        ("f10-mapping-hole", site(Mapping, Event::ResolveLookup, 1)),
        (
            "f11-unclaimed-registry-name",
            site(Mapping, Event::ResolveCoverage, 1),
        ),
        (
            "f12-intermediate-use",
            site(Mapping, Event::ResolveLookup, 0),
        ),
        (
            "f13-derive-malformed-gguf-name",
            site(Mapping, Event::DeriveEntry, 1),
        ),
    ];
    for (case, frontier) in frontiers {
        let declared = declaration(case);
        let body = mapping_only(
            declared.source.clone(),
            declared.mapping_input(),
            ModelLoadBudget::new(DEFAULT),
        );
        assert_eq!(body.progress(), Some(*frontier), "{case}");
        assert_eq!(
            body.interruption(),
            Some(ModelLoadInterrupted::Refused {
                phase: frontier.phase
            }),
            "{case}"
        );
    }
}

/// Partial custody at the frontiers: what each refused case keeps in its body.
#[test]
fn refused_registry_and_mapping_cases_retain_their_partial_progress() {
    // f01: `a.weight` and `b.weight` registered, facts and lengths retained.
    let body = registry_only(
        declaration("f01-duplicate-after-progress").source,
        ModelLoadBudget::new(DEFAULT),
    );
    let progress = body.registry_progress();
    assert_eq!(
        progress.tensors().keys().collect::<Vec<_>>(),
        ["a.weight", "b.weight"]
    );
    assert_eq!(progress.source_artifacts().len(), 1);
    assert_eq!(progress.artifact_lengths(), [2048]);
    assert!(body.registry().is_none());
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::DuplicateSourceTensor {
            name: "a.weight".into()
        })
    );

    // f03: owned names and indices and the sidecar tables.
    let body = registry_only(
        declaration("f03-missing-sidecar").source,
        ModelLoadBudget::new(DEFAULT),
    );
    let progress = body.registry_progress();
    assert_eq!(progress.names().len(), 2);
    assert_eq!(progress.indices().len(), 2);
    assert_eq!(progress.dependencies().len(), 2);
    assert_eq!(progress.users().len(), 2);

    // f04: degrees, users, an empty queue and nothing visited.
    let body = registry_only(
        declaration("f04-sidecar-cycle").source,
        ModelLoadBudget::new(DEFAULT),
    );
    let progress = body.registry_progress();
    assert_eq!(progress.dependencies(), [1, 1]);
    assert_eq!(progress.users(), [vec![1], vec![0]]);
    assert!(progress.ready().is_empty());
    assert_eq!(progress.visited(), 0);

    // f05: the edge already pushed before the incomplete group geometry refused.
    let body = registry_only(
        declaration("f05-incomplete-group").source,
        ModelLoadBudget::new(DEFAULT),
    );
    let pushed: usize = body.registry_progress().users().iter().map(Vec::len).sum();
    assert_eq!(pushed, 1);

    // f06: `a.weight` registered before the unnamed binding.
    let body = registry_only(
        declaration("f06-unnamed-binding").source,
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        body.registry_progress()
            .tensors()
            .keys()
            .collect::<Vec<_>>(),
        ["a.weight"]
    );

    // f07: nothing beyond the format clone.
    let body = registry_only(
        declaration("f07-max-artifact-tensors").source,
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        body.registry_progress().format(),
        Some(&WeightArtifactFormat::Gguf)
    );
    assert!(body.registry_progress().source_artifacts().is_empty());

    // f08 and f13: the partial derived mapping with one entry.
    for case in ["f08-derive-unknown-name", "f13-derive-malformed-gguf-name"] {
        let declared = declaration(case);
        let body = mapping_only(
            declared.source.clone(),
            declared.mapping_input(),
            ModelLoadBudget::new(DEFAULT),
        );
        assert_eq!(body.mapping_progress().derived().len(), 1, "{case}");
    }
    // f13: the derived entry is `a.weight`; the malformed name owns the 33-byte literal.
    let declared = declaration("f13-derive-malformed-gguf-name");
    let body = mapping_only(
        declared.source.clone(),
        declared.mapping_input(),
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        body.mapping_progress()
            .derived()
            .source_of(&CanonicalTensorName::new("a.weight").expect("canonical")),
        Some("a.weight")
    );
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::TensorMappingMismatch {
            canonical_name: "<malformed canonical tensor name>".into()
        })
    );

    // f10: resolved entry 0; f11: its one mapping entry resolved (the corpus table says "both
    // resolved entries", but f11 maps one of its two registry names — `b.weight` is the unclaimed
    // one — and its golden `(4,49,85,1)` is one lookup, one entry and two coverage checks);
    // f12: nothing resolved.
    for (case, resolved) in [
        ("f10-mapping-hole", 1),
        ("f11-unclaimed-registry-name", 1),
        ("f12-intermediate-use", 0),
    ] {
        let declared = declaration(case);
        let body = mapping_only(
            declared.source.clone(),
            declared.mapping_input(),
            ModelLoadBudget::new(DEFAULT),
        );
        assert_eq!(
            body.mapping_progress().resolved_entries().len(),
            resolved,
            "{case}"
        );
        assert!(body.resolved().is_none(), "{case}");
    }
}

// ---- budget against semantics (corpus 4.2: B14, B16) ------------------------------------------

/// B14: one unit short of `RegisterTensor 2` the budget wins and `DuplicateSourceTensor` is not
/// reported; with that unit the original duplicate refusal is deposited.
#[test]
fn b14_registry_budget_wins_one_unit_short_and_the_duplicate_wins_with_it() {
    let source = declaration("f01-duplicate-after-progress").source;
    let body = registry_only(source.clone(), ModelLoadBudget::new(limits(287)));
    assert_eq!(
        body.interruption(),
        Some(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(
        budget_cause(&body),
        Some(&ConstructionChargeRefusal::LimitExceeded {
            site: site(
                ConstructionPhase::Registry,
                ConstructionChargeEvent::RegisterTensor,
                2
            ),
            category: ConstructionChargeCategory::Work,
            used: 204,
            requested: 84,
            limit: 287,
        })
    );
    assert_eq!(body.charges().usage(), charge(8, 90, 204, 2));
    assert_eq!(
        body.registry_progress()
            .tensors()
            .keys()
            .collect::<Vec<_>>(),
        ["a.weight", "b.weight"]
    );
    assert_eq!(refusal(&body), None);

    let body = registry_only(source, ModelLoadBudget::new(limits(288)));
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::DuplicateSourceTensor {
            name: "a.weight".into()
        })
    );
    assert_eq!(body.charges().usage(), charge(10, 123, 288, 3));
    assert_eq!(body.charges().cause(), None);
}

/// B16: one unit short of `ResolveFinish` keeps the derived mapping and all three resolved
/// entries; with that unit the mapping completes at `(44,777,1683,12)`.
#[test]
fn b16_mapping_one_short_at_the_end_and_exact() {
    let declared = declaration("s01-registry-gguf-derive");
    let body = mapping_only(
        declared.source.clone(),
        declared.mapping_input(),
        ModelLoadBudget::new(limits(1682)),
    );
    assert_eq!(
        budget_cause(&body),
        Some(&ConstructionChargeRefusal::LimitExceeded {
            site: site(
                ConstructionPhase::Mapping,
                ConstructionChargeEvent::ResolveFinish,
                0
            ),
            category: ConstructionChargeCategory::Work,
            used: 1664,
            requested: 19,
            limit: 1682,
        })
    );
    assert_eq!(body.mapping_progress().derived().len(), 3);
    assert_eq!(body.mapping_progress().resolved_entries().len(), 3);
    assert!(body.resolved().is_none());
    assert!(matches!(
        body.into_outcome(),
        ModelLoadOutcome::Interrupted(_)
    ));

    let body = mapping_only(
        declared.source.clone(),
        declared.mapping_input(),
        ModelLoadBudget::new(limits(1683)),
    );
    assert_eq!(body.charges().usage(), charge(44, 777, 1683, 12));
    assert!(matches!(
        body.into_outcome(),
        ModelLoadOutcome::MappingComplete(_)
    ));
}

// ---- panic injection (corpus 4.3: X07, X08) ------------------------------------------------------

/// X07: a panic injected at `SidecarEdges 2` of s02 after real registry progress.
#[test]
fn x07_registry_panic_after_sidecar_progress_keeps_the_raw_payload_and_the_tables() {
    let tag = 0x0007_u64;
    let body = registry_only(
        declaration("s02-sidecar-fan-in-explicit").source,
        ModelLoadBudget::panicking_at(
            DEFAULT,
            site(
                ConstructionPhase::Registry,
                ConstructionChargeEvent::SidecarEdges,
                2,
            ),
            1,
            tag,
        ),
    );
    assert_eq!(
        body.interruption(),
        Some(ModelLoadInterrupted::Panic {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(body.charges().usage(), charge(25, 402, 894, 4));
    let payload = panic_payload(&body).expect("the raw payload");
    // The body keeps the very allocation the test lender raised (the value stays opaque).
    assert_eq!(
        Some(payload.address()),
        body.charges().raised_payload_address()
    );
    let progress = body.registry_progress();
    assert_eq!(progress.names().len(), 3);
    assert_eq!(progress.indices().len(), 3);
    // Registry order: `blk.0.ffn_down.scale` (0), `blk.0.ffn_down.weight` (1),
    // `blk.0.ffn_gate.weight` (2). The edges of indices 0 and 1 are in: index 1 uses the scale.
    assert_eq!(progress.dependencies(), [0, 1, 0]);
    assert_eq!(progress.users(), [vec![1], vec![], vec![]]);
    assert_eq!(body.charges().cause(), None);
    assert!(body.registry().is_none());
}

/// X08: a panic injected at `ResolveEntry 1` of s01 after the complete derivation.
#[test]
fn x08_mapping_panic_keeps_the_derived_mapping_and_the_first_resolved_entry() {
    let tag = 0x0008_u64;
    let declared = declaration("s01-registry-gguf-derive");
    let body = mapping_only(
        declared.source.clone(),
        declared.mapping_input(),
        ModelLoadBudget::panicking_at(
            DEFAULT,
            site(
                ConstructionPhase::Mapping,
                ConstructionChargeEvent::ResolveEntry,
                1,
            ),
            1,
            tag,
        ),
    );
    assert_eq!(
        body.interruption(),
        Some(ModelLoadInterrupted::Panic {
            phase: ConstructionPhase::Mapping
        })
    );
    assert_eq!(body.charges().usage(), charge(36, 616, 1283, 8));
    assert_eq!(
        panic_payload(&body).map(|payload| payload.address()),
        body.charges().raised_payload_address()
    );
    assert_eq!(body.mapping_progress().derived().len(), 3);
    assert_eq!(body.mapping_progress().resolved_entries().len(), 1);
    assert!(body.registry().is_some());
    assert!(body.resolved().is_none());
}

// ---- lifecycle fences (corpus 4.6: L04–L08) ------------------------------------------------------

/// L04: reentry after a successful registry deposits `Reentry`, keeps the registry at the same
/// address and the usage, and makes the outcome Interrupted.
#[test]
fn l04_reentry_after_success_is_a_protocol_refusal_with_the_registry_kept() {
    let mut body = ModelLoadBody::prepare(
        declaration("s01-registry-gguf-derive").source,
        ModelLoadPurpose::RegistryOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    TensorRegistry::of(&mut body).expect("the registry builds");
    let registry = address(body.registry().expect("registry"));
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
            violation: LoadProtocolViolation::Reentry
        })
    );
    assert_eq!(address(body.registry().expect("kept")), registry);
    assert_eq!(body.charges().usage(), charge(27, 339, 699, 6));
    let outcome = body.into_outcome();
    assert!(matches!(outcome, ModelLoadOutcome::Interrupted(_)));
    assert_eq!(address(outcome.body().registry().expect("kept")), registry);
}

/// L05: reentry after a refusal returns the stored marker and the same refusal reference.
#[test]
fn l05_reentry_after_refusal_returns_the_same_refusal() {
    let mut body = registry_only(
        declaration("f01-duplicate-after-progress").source,
        ModelLoadBudget::new(DEFAULT),
    );
    let first = address(refusal(&body).expect("refusal"));
    let usage = body.charges().usage();
    assert_eq!(
        TensorRegistry::of(&mut body),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(address(refusal(&body).expect("refusal")), first);
    assert!(matches!(
        refusal(&body),
        Some(ModelRuntimeRefusal::DuplicateSourceTensor { .. })
    ));
    assert_eq!(body.charges().usage(), usage);
}

/// L06: reentry after a budget stop returns `Budget` again with the lender cause unchanged.
#[test]
fn l06_reentry_after_budget_keeps_the_lender_cause() {
    let mut body = registry_only(
        declaration("f01-duplicate-after-progress").source,
        ModelLoadBudget::new(limits(287)),
    );
    let cause = budget_cause(&body).expect("lender cause").clone();
    let pointer = address(budget_cause(&body).expect("lender cause"));
    assert_eq!(
        TensorRegistry::of(&mut body),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(budget_cause(&body), Some(&cause));
    assert_eq!(address(budget_cause(&body).expect("lender cause")), pointer);
}

/// L07: reentry after a panic returns `Panic` again with the same payload.
#[test]
fn l07_reentry_after_panic_keeps_the_payload() {
    let tag = 0x0107_u64;
    let mut body = registry_only(
        declaration("s02-sidecar-fan-in-explicit").source,
        ModelLoadBudget::panicking_at(
            DEFAULT,
            site(
                ConstructionPhase::Registry,
                ConstructionChargeEvent::SidecarEdges,
                2,
            ),
            1,
            tag,
        ),
    );
    let pointer = panic_payload(&body).expect("payload").address();
    assert_eq!(Some(pointer), body.charges().raised_payload_address());
    assert_eq!(
        TensorRegistry::of(&mut body),
        Err(ModelLoadInterrupted::Panic {
            phase: ConstructionPhase::Registry
        })
    );
    assert_eq!(panic_payload(&body).expect("payload").address(), pointer);
}

/// L08: deriving on an explicit mapping request is the wrong purpose.
#[test]
fn l08_derive_on_an_explicit_request_is_the_wrong_purpose() {
    let declared = declaration("s02-sidecar-fan-in-explicit");
    let mut body = ModelLoadBody::prepare(
        declared.source.clone(),
        ModelLoadPurpose::MappingOnly(declared.mapping_input()),
        ModelLoadBudget::new(DEFAULT),
    );
    TensorRegistry::of(&mut body).expect("the registry builds");
    let usage = body.charges().usage();
    assert_eq!(
        CanonicalTensorMapping::derive(&mut body),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Mapping
        })
    );
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Mapping,
            violation: LoadProtocolViolation::WrongPurpose
        })
    );
    assert_eq!(body.charges().usage(), usage);
    assert_eq!(
        body.step(ModelLoadStep::Derive),
        ModelLoadPhaseState::Unentered
    );
}

/// Resolve before the registry on a `MappingOnly` body is a stage mismatch with no charge.
#[test]
fn resolve_before_the_registry_is_a_stage_mismatch() {
    let declared = declaration("s02-sidecar-fan-in-explicit");
    let mut body = ModelLoadBody::prepare(
        declared.source.clone(),
        ModelLoadPurpose::MappingOnly(declared.mapping_input()),
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        CanonicalTensorMapping::resolve(&mut body),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Mapping
        })
    );
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Mapping,
            violation: LoadProtocolViolation::StageMismatch
        })
    );
    assert_eq!(body.charges().usage(), ConstructionCharge::default());
}

// ---- outcomes (corpus 4.6: O01–O05) --------------------------------------------------------------

/// O01: the NPY artifact-stage fixture completes `ArtifactOnly`; a format with no reader is
/// Interrupted with `NoReaderForFormat`.
#[test]
fn o01_artifact_only_completes_on_npy_and_refuses_a_vendor_format() {
    let bytes = include_bytes!("fixtures/npy-source/f32-be-fortran.npy");
    let document = tenta_model_formats::npy::read_npy(
        bytes,
        tenta_model_formats::npy::NpyLimits::default(),
        None,
    )
    .expect("actual NPY");
    let source =
        tenta_model_runtime::NpyWeightSource::of(&document, "weight".into()).expect("source");
    let mut body = ModelLoadBody::prepare(
        source,
        ModelLoadPurpose::ArtifactOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    let stage = ArtifactStage::of(&mut body).expect("the original reader admits it");
    assert!(stage.metadata().is_some());
    assert!(matches!(
        body.into_outcome(),
        ModelLoadOutcome::ArtifactComplete(_)
    ));

    let mut vendor = declaration("s01-registry-gguf-derive").source;
    vendor.format = WeightArtifactFormat::Vendor {
        vendor: SemanticName::new("acme").expect("name"),
        format: SemanticName::new("blob").expect("name"),
        version: 1,
    };
    let mut body = ModelLoadBody::prepare(
        vendor,
        ModelLoadPurpose::ArtifactOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        ArtifactStage::of(&mut body).map(|_| ()),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Artifact
        })
    );
    // `ArtifactRead` `(1, fmt, 1 + fmt, 0)`, fmt = len("acme") + len("blob").
    assert_eq!(body.charges().usage(), charge(1, 8, 9, 0));
    assert!(matches!(
        refusal(&body),
        Some(ModelRuntimeRefusal::NoReaderForFormat { .. })
    ));
    assert!(matches!(
        body.into_outcome(),
        ModelLoadOutcome::Interrupted(_)
    ));
}

/// O02, O03 (declaration sources) and O05: Complete and Interrupted branches retain the same
/// whole owner — the source at its address and the lender's usage.
#[test]
fn o02_o03_o05_outcomes_keep_the_whole_owner() {
    let check = |case: &str, purpose_mapping: bool, complete: bool| {
        let declared = declaration(case);
        let body = if purpose_mapping {
            mapping_only(
                declared.source.clone(),
                declared.mapping_input(),
                ModelLoadBudget::new(DEFAULT),
            )
        } else {
            registry_only(declared.source.clone(), ModelLoadBudget::new(DEFAULT))
        };
        let source = address(body.source());
        let usage = body.charges().usage();
        let outcome = body.into_outcome();
        let is_complete = matches!(
            outcome,
            ModelLoadOutcome::RegistryComplete(_) | ModelLoadOutcome::MappingComplete(_)
        );
        assert_eq!(is_complete, complete, "{case}");
        assert_eq!(address(outcome.body().source()), source, "{case}");
        assert_eq!(outcome.body().charges().usage(), usage, "{case}");
    };
    check("s01-registry-gguf-derive", false, true);
    check("f03-missing-sidecar", false, false);
    check("s01-registry-gguf-derive", true, true);
    check("s02-sidecar-fan-in-explicit", true, true);
    check("f10-mapping-hole", true, false);
}

// ---- the build target contract (corpus 4.6: D01–D06; rules R6, R7) --------------------------------

/// What the scripted test builder does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Script {
    /// D01: deposit the result, return `Ok`.
    Deposit,
    /// D02: return `Ok` without a result.
    NoResult,
    /// D03: deposit a refusal, return `Builder`.
    Refuse,
    /// D04: return `Builder` without a refusal.
    MarkerOnly,
    /// D05: charge over the limit, ignore the stop, deposit a result, return `Ok`.
    SwallowBudget,
    /// D06: write into the partial, then refuse.
    PartialThenRefuse,
    /// n-7: charge at a common phase the body owns and pass the stop on.
    ChargeCommonPhase,
    /// A marker no builder may return.
    WrongMarker,
    /// A panic that escapes the builder.
    Panic,
    /// R7 / PP04: lend the target's lender to a nested graph-crate helper.
    NestedHelper,
}

/// The scripted builder's retained progress.
struct ScriptedPartial {
    steps: Vec<&'static str>,
    metadata: Option<usize>,
    helper: Option<HighGraphConstruction>,
}

/// The script, and the address of the payload box the builder raised when it panics.
struct ScriptedBuilder(Script, Option<usize>);

const OVERSIZED: ConstructionChargeRequest =
    ConstructionChargeRequest::Units(ConstructionCharge::new(0, 0, u64::MAX / 2, 0));

impl ModelGraphBuilder for ScriptedBuilder {
    type Source = DeclaredSource;
    type Partial = ScriptedPartial;
    type Graph = usize;
    type Refusal = String;

    fn build(
        &mut self,
        input: ModelGraphBuildInput<'_, DeclaredSource>,
        target: &mut ModelGraphBuildTarget<'_, ScriptedPartial, usize, String>,
    ) -> Result<(), ModelLoadInterrupted> {
        let associations = ConstructionPhase::SourceAssociations;
        target.partial().metadata = Some(address(input.metadata()) as usize);
        match self.0 {
            Script::Deposit => {
                target.deposit_result(
                    input.resolved().len() + input.metadata().len() + input.state_schema().len(),
                );
                Ok(())
            }
            Script::NoResult => Ok(()),
            Script::Refuse => {
                target.deposit_refusal(String::from("refused by the scripted builder"));
                Err(ModelLoadInterrupted::Builder {
                    phase: associations,
                })
            }
            Script::MarkerOnly => Err(ModelLoadInterrupted::Builder {
                phase: associations,
            }),
            Script::SwallowBudget => {
                let _ignored = target.charges().charge(
                    site(associations, ConstructionChargeEvent::BindNode, 0),
                    OVERSIZED,
                );
                target.deposit_result(1);
                Ok(())
            }
            Script::PartialThenRefuse => {
                target.partial().steps.push("progress before the refusal");
                target.deposit_refusal(String::from("refused after progress"));
                Err(ModelLoadInterrupted::Builder {
                    phase: associations,
                })
            }
            Script::ChargeCommonPhase => {
                let stop = target.charges().charge(
                    site(
                        ConstructionPhase::Registry,
                        ConstructionChargeEvent::RegistryStart,
                        0,
                    ),
                    OVERSIZED,
                );
                assert!(stop.is_err());
                Err(ModelLoadInterrupted::Budget {
                    phase: ConstructionPhase::Registry,
                })
            }
            Script::WrongMarker => Err(ModelLoadInterrupted::Refused {
                phase: ConstructionPhase::Build,
            }),
            Script::Panic => {
                let payload: Box<dyn Any + Send> = Box::new(0x0b0b_u64);
                self.1 = Some(address(payload.as_ref()) as usize);
                std::panic::resume_unwind(payload)
            }
            Script::NestedHelper => {
                let (partial, charges) = target.partial_and_charges();
                let helper = partial.helper.as_mut().expect("the helper construction");
                match ValidatedHighGraph::new(helper, charges) {
                    Ok(()) => {
                        target.deposit_result(2);
                        Ok(())
                    }
                    Err(tenta_graph::ConstructionInterrupted::Budget { phase }) => {
                        Err(ModelLoadInterrupted::Budget { phase })
                    }
                    Err(stop) => {
                        target.deposit_refusal(format!("helper stopped: {stop:?}"));
                        Err(ModelLoadInterrupted::Builder {
                            phase: stop.phase(),
                        })
                    }
                }
            }
        }
    }
}

/// g01 of the graph corpus: `TokenInput` then `TokenEmbedding`; validation charges
/// `(13,0,111,0)`.
fn g01_nodes() -> Vec<HighNode> {
    vec![
        HighNode {
            id: NodeId(0),
            operation: HighOperation::TokenInput,
            inputs: Vec::new(),
            output: TensorSpec {
                element_type: ElementType::U32,
                dimensions: vec![1, 4],
            },
            state_effects: Vec::new(),
        },
        HighNode {
            id: NodeId(1),
            operation: HighOperation::TokenEmbedding {
                weights: WeightEncoding::Q4K,
            },
            inputs: vec![NodeId(0)],
            output: TensorSpec {
                element_type: ElementType::F32,
                dimensions: vec![1, 4, 16],
            },
            state_effects: Vec::new(),
        },
    ]
}

/// The s01 declaration under the Graph purpose: its own hash and format, derived GGUF names.
fn graph_construction(
    script: Script,
    budget: ModelLoadBudget,
) -> ModelGraphConstruction<ScriptedBuilder> {
    let declared = declaration("s01-registry-gguf-derive");
    let component = ModelComponentRef::new(
        ComponentId::parse("b1-decl", 1).expect("component"),
        ComponentKind::Target,
        declared.source.hash.clone(),
        1,
        declared.source.format.clone(),
    );
    let mapping = declared.mapping_input();
    ModelGraphConstruction::prepare(
        declared.source,
        component,
        mapping,
        Vec::new(),
        ScriptedBuilder(script, None),
        ScriptedPartial {
            steps: Vec::new(),
            metadata: None,
            helper: (script == Script::NestedHelper)
                .then(|| HighGraphConstruction::holding(g01_nodes())),
        },
        budget,
    )
}

/// Artifact, bind, registry and map on the construction's own body, then the build stage.
fn run_graph(
    construction: &mut ModelGraphConstruction<ScriptedBuilder>,
) -> Result<(), ModelLoadInterrupted> {
    ArtifactStage::of(construction.stage_body())
        .and_then(ArtifactStage::bind)
        .and_then(tenta_model_runtime::ManifestStage::registry)
        .and_then(tenta_model_runtime::RegistryStage::map)
        .map(|_| ())?;
    MappedStage::build(construction)
}

/// The usage of s01's artifact, bind, registry and derived mapping under the Graph purpose:
/// `ArtifactRead (1,0,1,0)`, `BindChecks (2, max(id, ha + hc), 36, 0)` with `id = len("b1-decl/v1")
/// = 10` and `ha = hc = len("declared-artifact") = 17`, then the s01 registry and mapping goldens.
fn s01_graph_common_usage() -> ConstructionCharge {
    let goldens = Goldens::load();
    let case = "s01-registry-gguf-derive";
    sum(
        sum(charge(1, 0, 1, 0), charge(2, 34, 36, 0)),
        sum(
            goldens.registry(case),
            goldens.mapping(case).expect("mapping golden"),
        ),
    )
}

#[test]
fn d01_a_deposited_result_completes_with_the_result_readable() {
    let mut construction = graph_construction(Script::Deposit, ModelLoadBudget::new(DEFAULT));
    run_graph(&mut construction).expect("the build completes");
    assert_eq!(
        construction.body().charges().usage(),
        s01_graph_common_usage()
    );
    let ModelGraphOutcome::Complete(retained) = construction.into_outcome() else {
        panic!("Complete");
    };
    // Three resolved weights, one metadata entry, an empty state schema.
    assert_eq!(retained.construction().result(), Some(&4));
    assert_eq!(retained.construction().cause().map(|_| ()), None);
}

#[test]
fn d02_ok_without_a_result_is_build_without_result() {
    let mut construction = graph_construction(Script::NoResult, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Build
        })
    );
    assert!(matches!(
        construction.cause(),
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Refusal(
            ModelRuntimeRefusal::LoadProtocol {
                phase: ConstructionPhase::Build,
                violation: LoadProtocolViolation::BuildWithoutResult
            }
        )))
    ));
    assert!(matches!(
        construction.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
}

#[test]
fn d03_a_deposited_refusal_is_selected_by_reference() {
    let mut construction = graph_construction(Script::Refuse, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Builder {
            phase: ConstructionPhase::SourceAssociations
        })
    );
    let first = match construction.cause() {
        Some(ModelGraphCauseView::Builder(refusal)) => address(refusal),
        other => panic!("builder cause, found {other:?}"),
    };
    let second = match construction.cause() {
        Some(ModelGraphCauseView::Builder(refusal)) => address(refusal),
        other => panic!("builder cause, found {other:?}"),
    };
    assert_eq!(first, second);
    assert!(matches!(
        construction.body().cause(),
        Some(ModelLoadCauseView::Builder)
    ));
    let outcome = construction.into_outcome();
    assert!(matches!(outcome, ModelGraphOutcome::Interrupted(_)));
    match outcome.construction().cause() {
        Some(ModelGraphCauseView::Builder(refusal)) => {
            assert_eq!(address(refusal), first);
            assert_eq!(refusal, "refused by the scripted builder");
        }
        other => panic!("builder cause, found {other:?}"),
    }
}

#[test]
fn d04_a_builder_marker_without_a_refusal_is_a_protocol_refusal() {
    let mut construction = graph_construction(Script::MarkerOnly, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Build
        })
    );
    assert!(matches!(
        construction.cause(),
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Refusal(
            ModelRuntimeRefusal::LoadProtocol {
                violation: LoadProtocolViolation::BuilderMarkerWithoutCause,
                ..
            }
        )))
    ));
}

#[test]
fn d05_a_swallowed_budget_refusal_is_reported_as_budget() {
    let mut construction = graph_construction(Script::SwallowBudget, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::SourceAssociations
        })
    );
    let lender = address(
        construction
            .body()
            .charges()
            .cause()
            .expect("the lender holds the cause"),
    );
    match construction.cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Budget(cause))) => {
            assert_eq!(address(cause), lender);
            assert_eq!(
                cause.site(),
                site(
                    ConstructionPhase::SourceAssociations,
                    ConstructionChargeEvent::BindNode,
                    0
                )
            );
        }
        other => panic!("budget cause, found {other:?}"),
    }
    assert!(matches!(
        construction.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
}

#[test]
fn d06_the_outcome_retains_the_builder_partial() {
    let mut construction =
        graph_construction(Script::PartialThenRefuse, ModelLoadBudget::new(DEFAULT));
    assert!(run_graph(&mut construction).is_err());
    let outcome = construction.into_outcome();
    assert_eq!(
        outcome.construction().partial().steps,
        ["progress before the refusal"]
    );
    assert!(matches!(outcome, ModelGraphOutcome::Interrupted(_)));
}

/// n-7: a builder that charges at a phase the body owns is reported at `Build`; the lender keeps
/// the site as sent.
#[test]
fn a_builder_charge_at_a_common_phase_is_reported_at_build() {
    let mut construction =
        graph_construction(Script::ChargeCommonPhase, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Build
        })
    );
    assert_eq!(
        construction
            .body()
            .charges()
            .cause()
            .map(ConstructionChargeRefusal::site),
        Some(site(
            ConstructionPhase::Registry,
            ConstructionChargeEvent::RegistryStart,
            0
        ))
    );
}

#[test]
fn a_marker_no_builder_may_return_is_a_protocol_refusal() {
    let mut construction = graph_construction(Script::WrongMarker, ModelLoadBudget::new(DEFAULT));
    assert!(run_graph(&mut construction).is_err());
    assert!(matches!(
        construction.cause(),
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Refusal(
            ModelRuntimeRefusal::LoadProtocol {
                violation: LoadProtocolViolation::BuilderMarkerWithoutCause,
                ..
            }
        )))
    ));
}

/// A panic escaping the builder is kept by the build stage's guard with phase `Build` (PP06: the
/// payload address and tag are unchanged through the outcome).
#[test]
fn a_panic_escaping_the_builder_is_kept_at_build_through_the_outcome() {
    let mut construction = graph_construction(Script::Panic, ModelLoadBudget::new(DEFAULT));
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Panic {
            phase: ConstructionPhase::Build
        })
    );
    let pointer = match construction.cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Panic(payload))) => payload.address(),
        other => panic!("panic cause, found {other:?}"),
    };
    let outcome = construction.into_outcome();
    match outcome.construction().cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Panic(payload))) => {
            assert_eq!(payload.address(), pointer);
            // The very allocation the builder raised.
            assert_eq!(Some(pointer), outcome.construction().builder().1);
        }
        other => panic!("panic cause, found {other:?}"),
    }
}

/// R7 and PP04: a nested helper's budget stop, under the same cumulative lender, is the same
/// reference through the body, the lender and the construction.
#[test]
fn pp04_a_nested_helper_budget_stop_is_the_same_lender_cause_at_every_level() {
    let common = s01_graph_common_usage();
    // g01 validation needs (13,0,111,0); one unit short at its last event (B01 inside a build).
    let budget = ModelLoadBudget::new(limits(common.work + 110));
    let mut construction = graph_construction(Script::NestedHelper, budget);
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::HighValidation
        })
    );
    let lender = construction.body().charges().cause().expect("lender cause");
    assert_eq!(
        lender.site(),
        site(
            ConstructionPhase::HighValidation,
            ConstructionChargeEvent::CheckNode,
            1
        )
    );
    let lender = address(lender);
    match construction.body().cause() {
        Some(ModelLoadCauseView::Budget(cause)) => assert_eq!(address(cause), lender),
        other => panic!("budget cause, found {other:?}"),
    }
    match construction.cause() {
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Budget(cause))) => {
            assert_eq!(address(cause), lender);
        }
        other => panic!("budget cause, found {other:?}"),
    }
    // The helper construction in the partial keeps its raw nodes and no validated child.
    let helper = construction
        .partial()
        .helper
        .as_ref()
        .expect("helper construction");
    assert_eq!(helper.nodes().len(), 2);
    assert!(helper.validated().is_none());

    // With the unit it completes, and the helper's charges are part of the one cumulative usage.
    let budget = ModelLoadBudget::new(limits(common.work + 111));
    let mut construction = graph_construction(Script::NestedHelper, budget);
    run_graph(&mut construction).expect("completes");
    assert_eq!(
        delta(construction.body().charges().usage(), common),
        charge(13, 0, 111, 0)
    );
}

/// PP05: two `cause()` calls and the outcome's `cause()` return the same typed refusal.
#[test]
fn pp05_the_typed_refusal_is_one_reference_through_the_outcome() {
    let body = registry_only(
        declaration("f01-duplicate-after-progress").source,
        ModelLoadBudget::new(DEFAULT),
    );
    let first = address(refusal(&body).expect("refusal"));
    assert_eq!(address(refusal(&body).expect("refusal")), first);
    let outcome = body.into_outcome();
    assert_eq!(address(refusal(outcome.body()).expect("refusal")), first);
}

/// PP06 on a body: the panic payload's address and tag are unchanged through the outcome.
#[test]
fn pp06_the_panic_payload_is_one_allocation_through_the_outcome() {
    let tag = 0x0606_u64;
    let body = registry_only(
        declaration("s02-sidecar-fan-in-explicit").source,
        ModelLoadBudget::panicking_at(
            DEFAULT,
            site(
                ConstructionPhase::Registry,
                ConstructionChargeEvent::SidecarEdges,
                2,
            ),
            1,
            tag,
        ),
    );
    let pointer = panic_payload(&body).expect("payload").address();
    assert_eq!(Some(pointer), body.charges().raised_payload_address());
    let outcome = body.into_outcome();
    assert_eq!(
        panic_payload(outcome.body()).expect("payload").address(),
        pointer
    );
}

/// PP07: `registry()` and `resolved()` keep their addresses through `into_outcome`.
#[test]
fn pp07_completed_children_keep_their_addresses() {
    let declared = declaration("s01-registry-gguf-derive");
    let body = mapping_only(
        declared.source.clone(),
        declared.mapping_input(),
        ModelLoadBudget::new(DEFAULT),
    );
    let registry = address(body.registry().expect("registry"));
    let resolved = address(body.resolved().expect("resolved"));
    let outcome = body.into_outcome();
    assert_eq!(
        address(outcome.body().registry().expect("registry")),
        registry
    );
    assert_eq!(
        address(outcome.body().resolved().expect("resolved")),
        resolved
    );
}

/// PP08 (declaration source): the builder borrows the source's original metadata, not the
/// registry's historical clone.
#[test]
fn pp08_the_builder_borrows_the_original_metadata() {
    let mut construction = graph_construction(Script::Deposit, ModelLoadBudget::new(DEFAULT));
    run_graph(&mut construction).expect("completes");
    let original = address(
        construction
            .source()
            .declaration()
            .expect("declaration")
            .metadata(),
    ) as usize;
    let registry_clone =
        address(construction.body().registry().expect("registry").metadata()) as usize;
    assert_eq!(construction.partial().metadata, Some(original));
    assert_ne!(original, registry_clone);
    assert_eq!(
        construction.source().metadata(),
        construction.body().registry().expect("registry").metadata()
    );
}

// ---- lifetime (corpus 4.6: W01) -------------------------------------------------------------------

/// A declaration source that counts its own drop.
struct Witnessed {
    inner: DeclaredSource,
    drops: Rc<Cell<u32>>,
}

impl Drop for Witnessed {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}

impl WeightArtifactSource for Witnessed {
    fn format(&self) -> &WeightArtifactFormat {
        self.inner.format()
    }
    fn artifact_hash(&self) -> &ContentHash {
        self.inner.artifact_hash()
    }
    fn artifact_len(&self) -> u64 {
        self.inner.artifact_len()
    }
    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        self.inner.source_artifacts()
    }
    fn metadata(&self) -> &ArtifactMetadata {
        self.inner.metadata()
    }
    fn tensors(&self) -> &[SourceTensorDescriptor] {
        self.inner.tensors()
    }
}

/// W01: the source is dropped exactly once, when the outcome is dropped — through success,
/// refusal, panic and `into_outcome`, for Complete and Interrupted alike.
#[test]
fn w01_the_source_lives_until_the_outcome_is_dropped() {
    let runs: [(&str, Option<ModelLoadBudget>); 3] = [
        ("s01-registry-gguf-derive", None),
        ("f01-duplicate-after-progress", None),
        (
            "s02-sidecar-fan-in-explicit",
            Some(ModelLoadBudget::panicking_at(
                DEFAULT,
                site(
                    ConstructionPhase::Registry,
                    ConstructionChargeEvent::SidecarEdges,
                    2,
                ),
                1,
                1,
            )),
        ),
    ];
    for (case, budget) in runs {
        let drops = Rc::new(Cell::new(0));
        let source = Witnessed {
            inner: declaration(case).source,
            drops: Rc::clone(&drops),
        };
        let mut body = ModelLoadBody::prepare(
            source,
            ModelLoadPurpose::RegistryOnly,
            budget.unwrap_or_else(|| ModelLoadBudget::new(DEFAULT)),
        );
        let _ = TensorRegistry::of(&mut body);
        if case != "s01-registry-gguf-derive" {
            // Refused and panicked bodies are entered again: the fence leaves the source alone.
            let _ = TensorRegistry::of(&mut body);
        }
        assert_eq!(drops.get(), 0, "{case}: alive after the stages");
        let outcome = body.into_outcome();
        assert_eq!(
            matches!(outcome, ModelLoadOutcome::RegistryComplete(_)),
            case == "s01-registry-gguf-derive",
            "{case}"
        );
        assert_eq!(drops.get(), 0, "{case}: alive in the outcome");
        drop(outcome);
        assert_eq!(drops.get(), 1, "{case}: dropped with the outcome");
    }
}

// ---- the source child fence (rule R1(c)) -----------------------------------------------------------

/// A source owner whose declaration is not complete; it may hold its own first cause.
struct PendingSource {
    cause: Option<ModelRuntimeRefusal>,
}

impl ModelLoadSource for PendingSource {
    fn declaration(&self) -> Option<&dyn WeightArtifactSource> {
        None
    }

    fn source_cause(&self) -> Option<tenta_model_runtime::ModelLoadSourceCauseView<'_>> {
        self.cause
            .as_ref()
            .map(tenta_model_runtime::ModelLoadSourceCauseView::Refusal)
    }
}

/// R1(c): a missing source child whose owner holds a cause returns `Source` and selects that
/// cause by reference (the shape of L02/PP03, which the ONNX lane runs on its real source
/// construction); without a cause it is `SourceIncomplete` (L02c). Neither charges or enters.
#[test]
fn a_missing_source_child_selects_the_source_cause_or_is_source_incomplete() {
    let mut body = ModelLoadBody::prepare(
        PendingSource {
            cause: Some(ModelRuntimeRefusal::SourceGeometryInvalid(
                "ONNX unresolved external payload",
            )),
        },
        ModelLoadPurpose::ArtifactOnly,
        ModelLoadBudget::new(DEFAULT),
    );
    assert_eq!(
        ArtifactStage::of(&mut body).map(|_| ()),
        Err(ModelLoadInterrupted::Source)
    );
    let owned = address(body.source().cause.as_ref().expect("source cause"));
    match body.cause() {
        Some(ModelLoadCauseView::Source(
            tenta_model_runtime::ModelLoadSourceCauseView::Refusal(refusal),
        )) => assert_eq!(address(refusal), owned),
        other => panic!("source cause, found {other:?}"),
    }
    assert_eq!(body.charges().usage(), ConstructionCharge::default());
    assert_eq!(
        body.step(ModelLoadStep::Artifact),
        ModelLoadPhaseState::Unentered
    );
    // The stored first cause answers every later call the same way.
    assert_eq!(
        ArtifactStage::of(&mut body).map(|_| ()),
        Err(ModelLoadInterrupted::Source)
    );
    assert!(matches!(
        body.into_outcome(),
        ModelLoadOutcome::Interrupted(_)
    ));

    let mut body = ModelLoadBody::prepare(
        PendingSource { cause: None },
        ModelLoadPurpose::ArtifactOnly,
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

// ---- review findings H1 and M2 --------------------------------------------------------------------

/// H1: a body swapped into a stopped construction through `stage_body` cannot complete it. The
/// failed body (source, partial progress, first cause) escapes the swap, but the construction
/// refuses the replacement at the build stage and never selects Complete.
#[test]
fn a_body_swapped_through_stage_body_cannot_complete_the_construction() {
    let mut construction = graph_construction(
        Script::Deposit,
        ModelLoadBudget::new(ConstructionCharge { work: 0, ..DEFAULT }),
    );
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::Artifact
        })
    );
    let declared = declaration("s01-registry-gguf-derive");
    let component = ModelComponentRef::new(
        ComponentId::parse("b1-decl", 1).expect("component"),
        ComponentKind::Target,
        declared.source.hash.clone(),
        1,
        declared.source.format.clone(),
    );
    let replacement = ModelLoadBody::prepare(
        declared.source.clone(),
        ModelLoadPurpose::Graph {
            component,
            mapping: declared.mapping_input(),
            state_schema: Vec::new(),
        },
        ModelLoadBudget::new(DEFAULT),
    );
    let detached = std::mem::replace(construction.stage_body(), replacement);
    assert!(detached.cause().is_some());
    assert_eq!(
        run_graph(&mut construction),
        Err(ModelLoadInterrupted::Refused {
            phase: ConstructionPhase::Build
        })
    );
    assert!(matches!(
        construction.cause(),
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Refusal(
            ModelRuntimeRefusal::LoadProtocol {
                phase: ConstructionPhase::Build,
                violation: LoadProtocolViolation::StageMismatch
            }
        )))
    ));
    assert!(construction.result().is_none());
    assert!(matches!(
        construction.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));

    // Swapping the bodies of two constructions is caught the same way, on both sides.
    let mut first = graph_construction(Script::Deposit, ModelLoadBudget::new(DEFAULT));
    let mut second = graph_construction(Script::Deposit, ModelLoadBudget::new(DEFAULT));
    std::mem::swap(first.stage_body(), second.stage_body());
    for construction in [&mut first, &mut second] {
        assert_eq!(
            run_graph(construction),
            Err(ModelLoadInterrupted::Refused {
                phase: ConstructionPhase::Build
            })
        );
    }
    assert!(matches!(
        first.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
    assert!(matches!(
        second.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
}

/// M2 (fence R1(a) on its own): after `derive` stores a `WrongPurpose` refusal, `resolve` — which
/// the purpose and the stage order would otherwise admit — returns the stored marker, charges
/// nothing, does not enter, and keeps the original cause by reference.
#[test]
fn a_stored_first_cause_fences_a_stage_the_purpose_would_admit() {
    let declared = declaration("s02-sidecar-fan-in-explicit");
    let mut body = ModelLoadBody::prepare(
        declared.source.clone(),
        ModelLoadPurpose::MappingOnly(declared.mapping_input()),
        ModelLoadBudget::new(DEFAULT),
    );
    TensorRegistry::of(&mut body).expect("the registry builds");
    let stopped = ModelLoadInterrupted::Refused {
        phase: ConstructionPhase::Mapping,
    };
    assert_eq!(CanonicalTensorMapping::derive(&mut body), Err(stopped));
    let cause = address(refusal(&body).expect("WrongPurpose"));
    let usage = body.charges().usage();
    assert_eq!(CanonicalTensorMapping::resolve(&mut body), Err(stopped));
    assert_eq!(body.charges().usage(), usage);
    assert_eq!(
        body.step(ModelLoadStep::Resolve),
        ModelLoadPhaseState::Unentered
    );
    assert_eq!(address(refusal(&body).expect("kept")), cause);
    assert_eq!(
        refusal(&body),
        Some(&ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Mapping,
            violation: LoadProtocolViolation::WrongPurpose
        })
    );
    assert!(body.resolved().is_none());
}

/// Re-review N1: the identity check in `into_outcome` on its own. Two constructions each complete;
/// swapping their bodies afterwards leaves each with a Build-Returned body, no cause and a result,
/// so only the outcome's identity check stands between a construction and Complete with a body it
/// did not prepare.
#[test]
fn a_body_swapped_after_completion_selects_interrupted() {
    let mut first = graph_construction(Script::Deposit, ModelLoadBudget::new(DEFAULT));
    let mut second = graph_construction(Script::Deposit, ModelLoadBudget::new(DEFAULT));
    run_graph(&mut first).expect("the first build completes");
    run_graph(&mut second).expect("the second build completes");
    std::mem::swap(first.stage_body(), second.stage_body());
    for construction in [&first, &second] {
        assert!(construction.body().cause().is_none());
        assert_eq!(
            construction.body().step(ModelLoadStep::Build),
            ModelLoadPhaseState::Returned
        );
        assert!(construction.result().is_some());
    }
    assert!(matches!(
        first.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
    assert!(matches!(
        second.into_outcome(),
        ModelGraphOutcome::Interrupted(_)
    ));
}
