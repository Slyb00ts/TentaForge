// =============================================================================
// File: b1_corpus.rs
// Description: The B1 graph-validation corpus: original outcomes, charge goldens, budget and panic
//              frontiers and retained-scratch custody of ValidatedHighGraph/ValidatedCoreGraph::new.
// Example: cargo test -p tenta-graph --test b1_corpus
// =============================================================================

//! Inputs are this crate's own byte-identical copy of the packet's `.graph` fixtures
//! (`evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/corpus/graphs/`). Every number
//! asserted here is a golden of that packet's `tools/charge-goldens.txt` or `corpus.md` section 4.

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::PathBuf;
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionChargeCategory, ConstructionChargeEvent,
    ConstructionChargeRefusal, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionCharges, ConstructionInterrupted, ConstructionPhase, CoreGraphConstruction,
    GraphError, HighGraphConstruction, ValidatedCoreGraph, ValidatedHighGraph,
};
use tenta_ir::{
    CoreNode, CoreOperation, ElementType, HighNode, HighOperation, NodeId, PositionEncoding,
    ProjectionRole, StateKind, TensorSpec, WeightEncoding, state_effect,
};

/// SHA-256 of `tests/fixtures/b1/MANIFEST.sha256`. The same constant is pinned in the compiler and
/// architectures harnesses, so the three per-crate copies cannot drift apart.
const FIXTURE_MANIFEST_SHA256: &str =
    "6eac5afb3cd9172423eca97e2548da9b1b87bc55600a9cdd598a3604e0cfe695";

// ---- fixtures ----------------------------------------------------------------------------------

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/b1")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
}

#[test]
fn the_fixture_copy_is_byte_identical_to_the_shared_manifest() {
    let manifest = std::fs::read(fixture_dir().join("MANIFEST.sha256")).expect("manifest");
    assert_eq!(sha256_hex(&manifest), FIXTURE_MANIFEST_SHA256);
    let manifest = String::from_utf8(manifest).expect("utf-8 manifest");
    let mut listed = BTreeSet::new();
    for line in manifest.lines() {
        let (digest, name) = line.split_once("  ").expect("`<sha256>  <name>`");
        let bytes = std::fs::read(fixture_dir().join(name)).expect("listed fixture");
        assert_eq!(
            sha256_hex(&bytes),
            digest,
            "{name} differs from the manifest"
        );
        listed.insert(name.to_owned());
    }
    let present: BTreeSet<_> = std::fs::read_dir(fixture_dir())
        .expect("fixture directory")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .into_string()
                .expect("name")
        })
        .filter(|name| name != "MANIFEST.sha256")
        .collect();
    assert_eq!(present, listed);
    assert_eq!(listed.len(), 24);
}

#[derive(Debug)]
struct Fixture {
    phase: String,
    high: Vec<HighNode>,
    core: Vec<CoreNode>,
    expect_validation: String,
}

fn weight(text: &str) -> WeightEncoding {
    match text {
        "Q4K" => WeightEncoding::Q4K,
        "Q6K" => WeightEncoding::Q6K,
        "Q8_0" => WeightEncoding::Q8_0,
        "Nvfp4" => WeightEncoding::Nvfp4,
        other => panic!("unknown weight encoding {other}"),
    }
}

fn weights<const N: usize>(text: &str) -> [WeightEncoding; N] {
    let parsed: Vec<_> = text.split(',').map(weight).collect();
    parsed.try_into().expect("weight count")
}

fn role(text: &str) -> ProjectionRole {
    match text {
        "Query" => ProjectionRole::Query,
        "Key" => ProjectionRole::Key,
        "Value" => ProjectionRole::Value,
        "AttentionOutput" => ProjectionRole::AttentionOutput,
        other => panic!("unknown role {other}"),
    }
}

fn rotary(arguments: &str) -> PositionEncoding {
    match arguments.split_once(':') {
        Some(("Sectioned", sections)) => {
            let sections: Vec<u32> = sections
                .split(',')
                .map(|v| v.parse().expect("section"))
                .collect();
            PositionEncoding::SectionedRotary {
                sections: sections.try_into().expect("four sections"),
            }
        }
        None if arguments == "Full" => PositionEncoding::FullRotary,
        _ => panic!("unknown rotary {arguments}"),
    }
}

fn gate(text: &str) -> Option<WeightEncoding> {
    (text != "none").then(|| weight(text))
}

fn high_operation(text: &str) -> HighOperation {
    let (name, arguments) = text.split_once(':').unwrap_or((text, ""));
    match name {
        "TokenInput" => HighOperation::TokenInput,
        "TokenEmbedding" => HighOperation::TokenEmbedding {
            weights: weight(arguments),
        },
        "RmsNorm" => HighOperation::RmsNorm,
        "Projection" => {
            let (r, w) = arguments.split_once(':').expect("role:weights");
            HighOperation::Projection {
                role: role(r),
                weights: weight(w),
            }
        }
        "Rotary" => HighOperation::Rotary {
            encoding: rotary(arguments),
        },
        "CausalAttention" => HighOperation::CausalAttention {
            gate: gate(arguments),
        },
        "ResidualAdd" => HighOperation::ResidualAdd,
        "GatedSiluMlp" => {
            let [gate, up, down] = weights(arguments);
            HighOperation::GatedSiluMlp { gate, up, down }
        }
        "GatedDeltaNet" => {
            let [qkv, alpha, beta, output] = weights(arguments);
            HighOperation::GatedDeltaNet {
                qkv,
                alpha,
                beta,
                output,
            }
        }
        "LogitsProjection" => HighOperation::LogitsProjection {
            weights: weight(arguments),
        },
        other => panic!("unknown High operation {other}"),
    }
}

fn core_operation(text: &str) -> CoreOperation {
    let (name, arguments) = text.split_once(':').unwrap_or((text, ""));
    match name {
        "TokenInput" => CoreOperation::TokenInput,
        "EmbeddingGather" => CoreOperation::EmbeddingGather {
            weights: weight(arguments),
        },
        "RmsNorm" => CoreOperation::RmsNorm,
        "QuantizedProjection" => {
            let (r, w) = arguments.split_once(':').expect("role:weights");
            CoreOperation::QuantizedProjection {
                role: role(r),
                weights: weight(w),
            }
        }
        "Rotary" => CoreOperation::Rotary {
            encoding: rotary(arguments),
        },
        "KvCausalAttention" => CoreOperation::KvCausalAttention {
            gate: gate(arguments),
        },
        "Add" => CoreOperation::Add,
        "GatedSilu" => {
            let [gate, up, down] = weights(arguments);
            CoreOperation::GatedSilu { gate, up, down }
        }
        "DeltaConvolution" => CoreOperation::DeltaConvolution,
        "DeltaRecurrentUpdate" => {
            let [qkv, alpha, beta, output] = weights(arguments);
            CoreOperation::DeltaRecurrentUpdate {
                qkv,
                alpha,
                beta,
                output,
            }
        }
        "LogitsProjection" => CoreOperation::LogitsProjection {
            weights: weight(arguments),
        },
        other => panic!("unknown Core operation {other}"),
    }
}

struct NodeFields {
    id: NodeId,
    operation: String,
    inputs: Vec<NodeId>,
    output: TensorSpec,
    effects: Vec<tenta_ir::StateEffect>,
}

fn node_fields(words: &[&str]) -> NodeFields {
    let list = |text: &str| -> Vec<u64> {
        if text == "-" {
            Vec::new()
        } else {
            text.split(',')
                .map(|v| v.parse().expect("number"))
                .collect()
        }
    };
    let element_type = match words[3] {
        "U32" => ElementType::U32,
        "F32" => ElementType::F32,
        other => panic!("unknown element type {other}"),
    };
    let effects = if words[5] == "-" {
        Vec::new()
    } else {
        words[5]
            .split(',')
            .map(|kind| {
                state_effect(match kind {
                    "KvCache" => StateKind::KvCache,
                    "Convolution" => StateKind::Convolution,
                    "Recurrent" => StateKind::Recurrent,
                    other => panic!("unknown effect {other}"),
                })
            })
            .collect()
    };
    NodeFields {
        id: NodeId(words[0].parse().expect("id")),
        operation: words[1].to_owned(),
        inputs: list(words[2])
            .into_iter()
            .map(|v| NodeId(u32::try_from(v).expect("u32 id")))
            .collect(),
        // Built from the public fields, never through TensorSpec::new, so an invalid shape reaches
        // the validator (corpus.md section 2.1).
        output: TensorSpec {
            element_type,
            dimensions: list(words[4]),
        },
        effects,
    }
}

fn fixture(name: &str) -> Fixture {
    let text =
        std::fs::read_to_string(fixture_dir().join(format!("{name}.graph"))).expect("fixture file");
    let mut parsed = Fixture {
        phase: String::new(),
        high: Vec::new(),
        core: Vec::new(),
        expect_validation: String::new(),
    };
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        let words: Vec<&str> = rest.split_whitespace().collect();
        match key {
            "phase" => parsed.phase = rest.to_owned(),
            "node" if parsed.phase == "high" => {
                let fields = node_fields(&words);
                parsed.high.push(HighNode {
                    id: fields.id,
                    operation: high_operation(&fields.operation),
                    inputs: fields.inputs,
                    output: fields.output,
                    state_effects: fields.effects,
                });
            }
            "node" => {
                let fields = node_fields(&words);
                parsed.core.push(CoreNode {
                    id: fields.id,
                    operation: core_operation(&fields.operation),
                    inputs: fields.inputs,
                    output: fields.output,
                    state_effects: fields.effects,
                });
            }
            "expect-validation" => parsed.expect_validation = rest.to_owned(),
            _ => {}
        }
    }
    parsed
}

// ---- lenders -----------------------------------------------------------------------------------

/// Counts the charge calls of a default budget.
struct Counting {
    inner: ConstructionBudget,
    calls: u64,
}

impl Counting {
    fn new(limits: ConstructionCharge) -> Self {
        Self {
            inner: ConstructionBudget::new(limits),
            calls: 0,
        }
    }
}

impl ConstructionCharges for Counting {
    fn charge(
        &mut self,
        site: ConstructionChargeSite,
        request: ConstructionChargeRequest,
    ) -> Result<(), ConstructionInterrupted> {
        self.calls += 1;
        self.inner.charge(site, request)
    }
    fn usage(&self) -> ConstructionCharge {
        self.inner.usage()
    }
    fn limits(&self) -> ConstructionCharge {
        self.inner.limits()
    }
    fn cause(&self) -> Option<&ConstructionChargeRefusal> {
        self.inner.cause()
    }
}

/// The test-local panic injector of charge-contract.md section 3.4: it panics with `tag` at the
/// `occurrence`-th request for `site`, before delegating, so the panicking event charges nothing.
struct PanicAt {
    inner: ConstructionBudget,
    site: ConstructionChargeSite,
    occurrence: u64,
    seen: u64,
    calls: u64,
    tag: u64,
    /// The data address of the payload box this lender raised, recorded before it unwinds, so a
    /// test can show the construction retained that very allocation.
    raised: Option<usize>,
}

impl PanicAt {
    fn new(site: ConstructionChargeSite, occurrence: u64, tag: u64) -> Self {
        Self {
            inner: ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS),
            site,
            occurrence,
            seen: 0,
            calls: 0,
            tag,
            raised: None,
        }
    }
}

/// The data address of the payload box the lender raises, comparable with
/// `RetainedPanicView::address`.
fn payload_address(payload: &(dyn std::any::Any + Send)) -> usize {
    std::ptr::from_ref(payload).cast::<()>() as usize
}

impl ConstructionCharges for PanicAt {
    fn charge(
        &mut self,
        site: ConstructionChargeSite,
        request: ConstructionChargeRequest,
    ) -> Result<(), ConstructionInterrupted> {
        self.calls += 1;
        if site == self.site {
            self.seen += 1;
            if self.seen == self.occurrence {
                let payload: Box<dyn std::any::Any + Send> = Box::new(self.tag);
                self.raised = Some(payload_address(payload.as_ref()));
                std::panic::resume_unwind(payload)
            }
        }
        self.inner.charge(site, request)
    }
    fn usage(&self) -> ConstructionCharge {
        self.inner.usage()
    }
    fn limits(&self) -> ConstructionCharge {
        self.inner.limits()
    }
    fn cause(&self) -> Option<&ConstructionChargeRefusal> {
        self.inner.cause()
    }
}

fn limits(objects: u64, text: u64, work: u64, shape: u64) -> ConstructionCharge {
    ConstructionCharge::new(objects, text, work, shape)
}

fn with_work(work: u64) -> ConstructionCharge {
    ConstructionCharge {
        work,
        ..ConstructionBudget::DEFAULT_LIMITS
    }
}

fn site(
    phase: ConstructionPhase,
    event: ConstructionChargeEvent,
    item: u64,
) -> ConstructionChargeSite {
    ConstructionChargeSite::new(phase, event, item)
}

const HIGH: ConstructionPhase = ConstructionPhase::HighValidation;

// ---- original outcomes -------------------------------------------------------------------------

/// Runs the fixture's own phase under default limits; returns the outcome in the Debug form the
/// fixtures write, and the usage.
fn run(name: &str) -> (String, ConstructionCharge, u64) {
    let fixture = fixture(name);
    let mut lender = Counting::new(ConstructionBudget::DEFAULT_LIMITS);
    let outcome = if fixture.phase == "high" {
        let mut original = HighGraphConstruction::holding(fixture.high);
        match ValidatedHighGraph::new(&mut original, &mut lender) {
            Ok(()) => "Ok".to_owned(),
            Err(ConstructionInterrupted::Semantic { phase: HIGH }) => {
                format!("{:?}", original.refusal().expect("deposited refusal"))
            }
            Err(other) => panic!("{name}: unexpected stop {other:?}"),
        }
    } else {
        let mut original = CoreGraphConstruction::holding(fixture.core);
        match ValidatedCoreGraph::new(&mut original, &mut lender) {
            Ok(()) => "Ok".to_owned(),
            Err(ConstructionInterrupted::Semantic {
                phase: ConstructionPhase::CoreValidation,
            }) => format!("{:?}", original.refusal().expect("deposited refusal")),
            Err(other) => panic!("{name}: unexpected stop {other:?}"),
        }
    };
    (outcome, lender.usage(), lender.calls)
}

#[test]
fn every_fixture_keeps_its_original_validation_outcome() {
    let names = [
        "g01-valid-two-node",
        "g02-empty",
        "g03-duplicate-id",
        "g04-duplicate-before-missing-input",
        "g05-missing-input-in-id-order",
        "g06-self-cycle",
        "g07-cycle-before-order",
        "g08-forward-reference",
        "g09-rank-zero-output",
        "g10-zero-dimension",
        "g11-element-count-limit",
        "g12-wrong-input-count",
        "g13-wrong-dtype",
        "g14-shape-mismatch",
        "g15-illegal-effects",
        "g16-sparse-ids-near-max",
        "c01-core-delta-chain",
        "c02-core-recurrence-wrong-effect",
        "l01-deltanet-ordered",
        "l02-overflow-initial",
        "l03-overflow-before-convolution",
        "l04-overflow-before-recurrence",
        "a01-architecture-attention-seq4",
        "a02-architecture-delta-seq4",
    ];
    for name in names {
        let expected = fixture(name).expect_validation;
        let (outcome, _, _) = run(name);
        assert_eq!(outcome, expected, "{name}");
    }
}

#[test]
fn validation_charge_goldens() {
    // (fixture, events, usage) from charge-goldens.txt "## graph validation".
    for (name, events, usage) in [
        ("g01-valid-two-node", 19, limits(13, 0, 111, 0)),
        ("g16-sparse-ids-near-max", 19, limits(13, 0, 111, 0)),
        ("c01-core-delta-chain", 39, limits(29, 0, 291, 0)),
        (
            "a01-architecture-attention-seq4",
            163,
            limits(116, 0, 1791, 0),
        ),
        ("a02-architecture-delta-seq4", 101, limits(73, 0, 930, 0)),
        ("l01-deltanet-ordered", 29, limits(22, 0, 177, 0)),
    ] {
        let (outcome, used, calls) = run(name);
        assert_eq!(outcome, "Ok", "{name}");
        assert_eq!(used, usage, "{name}");
        assert_eq!(calls, events, "{name}");
    }
}

// ---- custody of the scratch after a semantic refusal -------------------------------------------

fn refused_high(name: &str) -> HighGraphConstruction {
    let mut original = HighGraphConstruction::holding(fixture(name).high);
    let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Semantic { phase: HIGH })
    );
    assert_eq!(lender.cause(), None);
    assert!(original.validated().is_none());
    original
}

#[test]
fn a_semantic_refusal_retains_the_raw_nodes_and_the_scratch() {
    let g03 = refused_high("g03-duplicate-id");
    assert_eq!(g03.nodes().len(), 2);
    assert_eq!(g03.scratch().ids(), &BTreeSet::from([NodeId(0)]));
    assert_eq!(g03.refusal(), Some(&GraphError::DuplicateNode(NodeId(0))));
    assert_eq!(
        g03.interruption(),
        Some(ConstructionInterrupted::Semantic { phase: HIGH })
    );

    let g05 = refused_high("g05-missing-input-in-id-order");
    assert_eq!(
        g05.scratch()
            .dependencies()
            .iter()
            .map(|(id, at)| (id.0, *at))
            .collect::<Vec<_>>(),
        vec![(1, 1), (5, 0)]
    );
    assert_eq!(
        g05.progress(),
        Some(site(HIGH, ConstructionChargeEvent::CheckInputsExist, 1))
    );

    let g06 = refused_high("g06-self-cycle");
    assert_eq!(g06.scratch().visiting(), &BTreeSet::from([NodeId(1)]));

    let g07 = refused_high("g07-cycle-before-order");
    assert_eq!(
        g07.scratch().visiting(),
        &BTreeSet::from([NodeId(1), NodeId(2)])
    );
    assert_eq!(g07.refusal(), Some(&GraphError::Cycle(NodeId(1))));

    let g08 = refused_high("g08-forward-reference");
    assert_eq!(g08.scratch().positions().len(), 2);
    assert_eq!(g08.scratch().positions()[&NodeId(1)], 0);

    let g12 = refused_high("g12-wrong-input-count");
    assert_eq!(g12.scratch().outputs().len(), 3);
    assert_eq!(g12.refusal(), Some(&GraphError::WrongInputCount(NodeId(2))));
}

#[test]
fn success_moves_the_raw_nodes_into_the_completed_child() {
    let mut original = HighGraphConstruction::holding(fixture("g01-valid-two-node").high);
    let raw = original.nodes().as_ptr();
    let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    ValidatedHighGraph::new(&mut original, &mut lender).expect("valid");
    let graph = original.validated().expect("completed child");
    assert_eq!(graph.nodes().as_ptr(), raw, "moved, not cloned");
    assert_eq!(lender.usage(), limits(13, 0, 111, 0));
    // Re-entering a construction is a protocol stop with no effect.
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Protocol { phase: HIGH })
    );
    assert_eq!(lender.usage(), limits(13, 0, 111, 0));
}

// ---- budget against real inputs (corpus.md section 4.2) ----------------------------------------

fn budget_stop(
    name: &str,
    limit: ConstructionCharge,
) -> (HighGraphConstruction, ConstructionBudget) {
    let mut original = HighGraphConstruction::holding(fixture(name).high);
    let mut lender = ConstructionBudget::new(limit);
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Budget { phase: HIGH })
    );
    assert!(original.validated().is_none());
    assert_eq!(original.refusal(), None);
    (original, lender)
}

#[test]
fn b01_one_short_at_the_last_event() {
    let (original, lender) = budget_stop("g01-valid-two-node", with_work(110));
    let at = site(HIGH, ConstructionChargeEvent::CheckNode, 1);
    assert_eq!(
        lender.cause(),
        Some(&ConstructionChargeRefusal::LimitExceeded {
            site: at,
            category: ConstructionChargeCategory::Work,
            used: 85,
            requested: 26,
            limit: 110,
        })
    );
    assert_eq!(lender.usage(), limits(12, 0, 85, 0));
    assert_eq!(original.progress(), Some(at));
    assert_eq!(original.nodes().len(), 2);
    let scratch = original.scratch();
    assert_eq!(scratch.ids().len(), 2);
    assert_eq!(scratch.dependencies().len(), 2);
    assert_eq!(scratch.visited().len(), 2);
    assert_eq!(scratch.positions().len(), 2);
    assert_eq!(scratch.outputs().len(), 2);
}

#[test]
fn b02_exact_fit() {
    let mut original = HighGraphConstruction::holding(fixture("g01-valid-two-node").high);
    let mut lender = ConstructionBudget::new(with_work(111));
    assert_eq!(ValidatedHighGraph::new(&mut original, &mut lender), Ok(()));
    assert_eq!(lender.usage(), limits(13, 0, 111, 0));
}

#[test]
fn b03_objects_one_short() {
    let (_, lender) = budget_stop(
        "g01-valid-two-node",
        ConstructionCharge {
            objects: 12,
            ..ConstructionBudget::DEFAULT_LIMITS
        },
    );
    let cause = lender.cause().expect("cause");
    assert_eq!(
        cause.site(),
        site(HIGH, ConstructionChargeEvent::CheckNode, 1)
    );
    assert!(matches!(
        cause,
        ConstructionChargeRefusal::LimitExceeded {
            category: ConstructionChargeCategory::Objects,
            used: 12,
            requested: 1,
            ..
        }
    ));
    assert_eq!(lender.usage().work, 85);
}

#[test]
fn b04_zero_budget_stops_before_anything_ran() {
    let (original, lender) = budget_stop("g01-valid-two-node", limits(0, 0, 0, 0));
    assert_eq!(
        lender.cause().map(ConstructionChargeRefusal::site),
        Some(site(HIGH, ConstructionChargeEvent::CollectId, 0))
    );
    assert!(original.scratch().ids().is_empty());
    assert_eq!(lender.usage(), ConstructionCharge::default());
}

#[test]
fn b04b_an_empty_graph_is_refused_with_no_event_even_under_a_zero_budget() {
    let mut original = HighGraphConstruction::holding(Vec::new());
    let mut lender = ConstructionBudget::new(limits(0, 0, 0, 0));
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Semantic { phase: HIGH })
    );
    assert_eq!(original.refusal(), Some(&GraphError::EmptyGraph));
    assert_eq!(lender.usage(), ConstructionCharge::default());
    assert_eq!(lender.cause(), None);
}

#[test]
fn b05_budget_wins_against_a_later_semantic_refusal() {
    let (original, lender) = budget_stop("g03-duplicate-id", with_work(5));
    assert!(matches!(
        lender.cause(),
        Some(ConstructionChargeRefusal::LimitExceeded {
            site,
            used: 3,
            requested: 3,
            ..
        }) if *site == ConstructionChargeSite::new(HIGH, ConstructionChargeEvent::CollectId, 1)
    ));
    assert_eq!(original.refusal(), None);
}

#[test]
fn b05b_the_semantic_refusal_wins_once_its_event_is_paid() {
    let mut original = HighGraphConstruction::holding(fixture("g03-duplicate-id").high);
    let mut lender = ConstructionBudget::new(with_work(6));
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Semantic { phase: HIGH })
    );
    assert_eq!(
        original.refusal(),
        Some(&GraphError::DuplicateNode(NodeId(0)))
    );
    assert_eq!(lender.usage(), limits(2, 0, 6, 0));
}

/// Review n-5: a helper handed a lender that already holds a cause stops at its first event with
/// no operation and the cause unchanged; an empty graph is still `EmptyGraph`.
#[test]
fn a_pre_held_cause_stops_the_first_event_and_never_hides_empty_graph() {
    let mut lender = ConstructionBudget::new(limits(0, 0, 0, 0));
    let earlier = site(
        ConstructionPhase::Registry,
        ConstructionChargeEvent::RegistryStart,
        0,
    );
    let _ = lender.charge(
        earlier,
        ConstructionChargeRequest::Units(limits(1, 0, 0, 0)),
    );
    let cause: *const ConstructionChargeRefusal = lender.cause().expect("held cause");

    let mut original = HighGraphConstruction::holding(fixture("g01-valid-two-node").high);
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Budget { phase: HIGH })
    );
    assert!(original.scratch().ids().is_empty());
    assert_eq!(
        original.progress(),
        Some(site(HIGH, ConstructionChargeEvent::CollectId, 0))
    );
    assert!(std::ptr::eq(cause, lender.cause().expect("cause")));
    assert_eq!(
        lender.cause().map(ConstructionChargeRefusal::site),
        Some(earlier)
    );

    let mut empty = HighGraphConstruction::holding(Vec::new());
    assert_eq!(
        ValidatedHighGraph::new(&mut empty, &mut lender),
        Err(ConstructionInterrupted::Semantic { phase: HIGH })
    );
    assert_eq!(empty.refusal(), Some(&GraphError::EmptyGraph));
}

// ---- panic controls (corpus.md section 4.3) ----------------------------------------------------

fn panicked(
    name: &str,
    at: ConstructionChargeSite,
    occurrence: u64,
    tag: u64,
) -> (HighGraphConstruction, PanicAt) {
    let mut original = HighGraphConstruction::holding(fixture(name).high);
    let mut lender = PanicAt::new(at, occurrence, tag);
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Panic { phase: HIGH })
    );
    // The construction holds the very allocation the lender raised (its value is opaque).
    let retained = original.panic_payload().map(|payload| payload.address());
    assert!(lender.raised.is_some());
    assert_eq!(retained, lender.raised, "tag {tag:#x}");
    assert!(original.validated().is_none());
    assert_eq!(original.refusal(), None);
    (original, lender)
}

#[test]
fn x01_panic_at_the_first_check_node() {
    let at = site(HIGH, ConstructionChargeEvent::CheckNode, 0);
    let (original, lender) = panicked("g01-valid-two-node", at, 1, 0x0001);
    assert_eq!(lender.calls, 18);
    assert_eq!(lender.usage(), limits(12, 0, 73, 0));
    assert_eq!(original.progress(), Some(at));
    let scratch = original.scratch();
    assert_eq!(original.nodes().len(), 2);
    assert_eq!(scratch.ids().len(), 2);
    assert_eq!(scratch.dependencies().len(), 2);
    assert_eq!(scratch.visited(), &BTreeSet::from([NodeId(0), NodeId(1)]));
    assert_eq!(scratch.positions().len(), 2);
    assert_eq!(scratch.outputs().len(), 2);
    // The construction holds the very allocation the lender raised, not an equal copy.
    let retained = original.panic_payload().map(|payload| payload.address());
    assert!(lender.raised.is_some());
    assert_eq!(retained, lender.raised);
}

#[test]
fn x02_panic_inside_the_recursive_visit() {
    let at = site(HIGH, ConstructionChargeEvent::VisitEntry, 0);
    let (original, lender) = panicked("g01-valid-two-node", at, 2, 0x0002);
    assert_eq!(lender.calls, 11);
    assert_eq!(lender.usage(), limits(8, 0, 47, 0));
    let scratch = original.scratch();
    assert_eq!(scratch.visiting(), &BTreeSet::from([NodeId(1)]));
    assert_eq!(scratch.visited(), &BTreeSet::from([NodeId(0)]));
    assert_eq!(scratch.dependencies().len(), 2);
    assert_eq!(scratch.ids().len(), 2);
}

#[test]
fn x09_a_panic_after_a_held_cause_keeps_that_cause() {
    let at = site(HIGH, ConstructionChargeEvent::CollectId, 0);
    let mut lender = PanicAt::new(at, 1, 0x0009);
    let earlier = site(
        ConstructionPhase::Artifact,
        ConstructionChargeEvent::ArtifactRead,
        0,
    );
    let _ = lender.inner.charge(
        earlier,
        ConstructionChargeRequest::CalculationOverflow {
            category: ConstructionChargeCategory::Work,
        },
    );
    let held = lender.cause().cloned();
    let usage = lender.usage();
    let mut original = HighGraphConstruction::holding(fixture("g01-valid-two-node").high);
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        Err(ConstructionInterrupted::Panic { phase: HIGH })
    );
    assert_eq!(lender.calls, 1);
    assert_eq!(lender.cause().cloned(), held);
    assert_eq!(lender.usage(), usage);
    assert!(lender.raised.is_some());
    assert_eq!(
        original.panic_payload().map(|payload| payload.address()),
        lender.raised
    );
}

// ---- re-entry after a stop (review M2) --------------------------------------------------------

/// A second `new` on a construction that already stopped is a protocol stop with no effect: the
/// first refusal, budget cause or payload stays the same value at the same address and no usage is
/// charged. Without the entry fence the passes would re-run over the old scratch.
#[test]
fn re_entry_after_a_refusal_a_budget_stop_or_a_panic_is_protocol_and_keeps_the_first_cause() {
    let protocol = Err(ConstructionInterrupted::Protocol { phase: HIGH });

    // After a semantic refusal (g03).
    let mut original = refused_high("g03-duplicate-id");
    let refusal: *const GraphError = original.refusal().expect("refusal");
    let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        protocol
    );
    assert!(std::ptr::eq(refusal, original.refusal().expect("refusal")));
    assert_eq!(
        original.refusal(),
        Some(&GraphError::DuplicateNode(NodeId(0)))
    );
    assert_eq!(original.scratch().ids(), &BTreeSet::from([NodeId(0)]));
    assert_eq!(lender.usage(), ConstructionCharge::default());
    assert_eq!(
        original.interruption(),
        Some(ConstructionInterrupted::Semantic { phase: HIGH })
    );

    // After a budget stop (B01), on the same lender.
    let (mut original, mut lender) = budget_stop("g01-valid-two-node", with_work(110));
    let cause: *const ConstructionChargeRefusal = lender.cause().expect("cause");
    let usage = lender.usage();
    let progress = original.progress();
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        protocol
    );
    assert!(std::ptr::eq(cause, lender.cause().expect("cause")));
    assert_eq!(lender.usage(), usage);
    assert_eq!(original.progress(), progress);
    assert_eq!(original.refusal(), None);

    // After a panic (X01), with a fresh lender that would accept every charge.
    let at = site(HIGH, ConstructionChargeEvent::CheckNode, 0);
    let (mut original, panicking) = panicked("g01-valid-two-node", at, 1, 0x0001);
    let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    assert_eq!(
        ValidatedHighGraph::new(&mut original, &mut lender),
        protocol
    );
    assert_eq!(
        original.panic_payload().map(|payload| payload.address()),
        panicking.raised
    );
    assert_eq!(lender.usage(), ConstructionCharge::default());
    assert!(original.validated().is_none());
    assert_eq!(
        original.interruption(),
        Some(ConstructionInterrupted::Panic { phase: HIGH })
    );
}
