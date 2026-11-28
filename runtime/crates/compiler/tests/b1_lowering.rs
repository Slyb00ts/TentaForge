// =============================================================================
// File: b1_lowering.rs
// Description: The B1 lowering corpus: lower_to_core goldens, its three original NodeIdOverflow
//              frontiers, budget and panic stops with retained emitted nodes, and the cumulative lender.
// Example: cargo test -p tenta-compiler --features fixture --test b1_lowering
// =============================================================================

//! Inputs are this crate's own byte-identical copy of the packet's `.graph` fixtures
//! (`evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/corpus/graphs/`). Every number
//! asserted here is a golden of that packet's `tools/charge-goldens.txt` or `corpus.md` section 4.
//!
//! The lowering lane changes the formerly frozen P01 region: its review carries TF-P02-008's
//! obligation that the change passes the GPU frozen-token check before review. This harness is
//! CPU-only and is not that check.

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::PathBuf;
use tenta_compiler::{CompilerError, P01LoweringConstruction, lower_to_core};
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionChargeCategory, ConstructionChargeEvent,
    ConstructionChargeRefusal, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionCharges, ConstructionInterrupted, ConstructionPhase, HighGraphConstruction,
    ValidatedHighGraph,
};
use tenta_ir::{
    CoreNode, CoreOperation, ElementType, HighNode, HighOperation, NodeId, PositionEncoding,
    ProjectionRole, StateKind, TensorSpec, WeightEncoding, state_effect,
};

/// SHA-256 of `tests/fixtures/b1/MANIFEST.sha256`; the same constant is pinned in the graph and
/// architectures harnesses.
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
    expect_lowering: String,
    expect_capabilities: Vec<String>,
    expect_emitted: Vec<u32>,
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
        expect_lowering: String::new(),
        expect_capabilities: Vec::new(),
        expect_emitted: Vec::new(),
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
            "node" | "core" => {
                let fields = node_fields(&words);
                parsed.core.push(CoreNode {
                    id: fields.id,
                    operation: core_operation(&fields.operation),
                    inputs: fields.inputs,
                    output: fields.output,
                    state_effects: fields.effects,
                });
            }
            "expect-lowering" => parsed.expect_lowering = rest.to_owned(),
            "expect-capabilities" => {
                parsed.expect_capabilities = rest.split(',').map(str::to_owned).collect();
            }
            "expect-emitted-before-refusal" if rest != "-" => {
                parsed.expect_emitted = rest.split(',').map(|v| v.parse().expect("id")).collect();
            }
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
    /// The data address of the payload box raised, recorded before unwinding.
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
                self.raised = Some(std::ptr::from_ref(payload.as_ref()).cast::<()>() as usize);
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

const LOWERING: ConstructionPhase = ConstructionPhase::CoreLowering;

/// Validates the fixture's High nodes with a separate lender, so that the lowering lender counts
/// only the lowering events and the nested Core validation (the charge table's "lower" goldens).
fn validated(name: &str) -> (Fixture, HighGraphConstruction) {
    let mut fixture = fixture(name);
    let mut high = HighGraphConstruction::holding(std::mem::take(&mut fixture.high));
    let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    ValidatedHighGraph::new(&mut high, &mut lender).expect("every lowering fixture validates");
    (fixture, high)
}

fn lower(
    name: &str,
    lender: &mut dyn ConstructionCharges,
) -> (
    Fixture,
    P01LoweringConstruction,
    Result<(), ConstructionInterrupted>,
) {
    let (fixture, high) = validated(name);
    let mut original = P01LoweringConstruction::new();
    let outcome = lower_to_core(high.validated().expect("validated"), &mut original, lender);
    (fixture, original, outcome)
}

fn emitted_ids(original: &P01LoweringConstruction) -> Vec<u32> {
    original.emitted().iter().map(|node| node.id.0).collect()
}

#[test]
fn healthy_lowerings_match_their_node_lists_capabilities_and_charge_goldens() {
    for (name, events, usage) in [
        ("g01-valid-two-node", 24, limits(19, 0, 137, 5)),
        ("l01-deltanet-ordered", 47, limits(45, 0, 351, 11)),
        (
            "a01-architecture-attention-seq4",
            196,
            limits(180, 0, 2165, 47),
        ),
        ("a02-architecture-delta-seq4", 133, limits(122, 0, 1233, 32)),
    ] {
        let mut lender = Counting::new(ConstructionBudget::DEFAULT_LIMITS);
        let (fixture, original, outcome) = lower(name, &mut lender);
        assert_eq!(outcome, Ok(()), "{name}");
        assert_eq!(fixture.expect_lowering, "Ok", "{name}");
        let program = original.lowered().expect("completed program");
        assert_eq!(program.graph.nodes(), fixture.core.as_slice(), "{name}");
        let capabilities: BTreeSet<String> = program
            .required_capabilities
            .iter()
            .map(|capability| format!("{capability:?}"))
            .collect();
        let expected: BTreeSet<String> = fixture.expect_capabilities.iter().cloned().collect();
        assert_eq!(capabilities, expected, "{name}");
        assert_eq!(lender.usage(), usage, "{name}");
        assert_eq!(lender.calls, events, "{name}");
        assert!(original.validation().is_none());
        assert_eq!(original.refusal(), None);
    }
}

#[test]
fn the_three_original_overflow_frontiers_keep_what_was_emitted() {
    for (name, events, usage) in [
        ("l02-overflow-initial", 1, limits(0, 0, 4, 0)),
        ("l03-overflow-before-convolution", 7, limits(12, 0, 50, 8)),
        ("l04-overflow-before-recurrence", 8, limits(16, 0, 60, 11)),
    ] {
        let mut lender = Counting::new(ConstructionBudget::DEFAULT_LIMITS);
        let (fixture, original, outcome) = lower(name, &mut lender);
        assert_eq!(fixture.expect_lowering, "NodeIdOverflow", "{name}");
        assert_eq!(
            outcome,
            Err(ConstructionInterrupted::Semantic { phase: LOWERING })
        );
        assert_eq!(
            original.refusal(),
            Some(&CompilerError::NodeIdOverflow),
            "{name}"
        );
        assert_eq!(emitted_ids(&original), fixture.expect_emitted, "{name}");
        assert!(original.lowered().is_none() && original.validation().is_none());
        assert_eq!(lender.usage(), usage, "{name}");
        assert_eq!(lender.calls, events, "{name}");
        assert_eq!(lender.cause(), None);
    }
}

fn budget_stop(name: &str, work: u64) -> (P01LoweringConstruction, ConstructionBudget) {
    let mut lender = ConstructionBudget::new(ConstructionCharge {
        work,
        ..ConstructionBudget::DEFAULT_LIMITS
    });
    let (_, original, outcome) = lower(name, &mut lender);
    assert_eq!(
        outcome,
        Err(ConstructionInterrupted::Budget { phase: LOWERING })
    );
    assert_eq!(original.refusal(), None);
    (original, lender)
}

#[test]
fn b07_the_lowering_start_is_paid_before_anything_runs() {
    let (original, lender) = budget_stop("l02-overflow-initial", 3);
    let at = ConstructionChargeSite::new(LOWERING, ConstructionChargeEvent::LoweringStart, 0);
    assert_eq!(
        lender.cause().map(ConstructionChargeRefusal::site),
        Some(at)
    );
    assert_eq!(original.next_id(), None);
    assert!(original.emitted().is_empty());
}

#[test]
fn b08_budget_before_the_convolution() {
    let (original, lender) = budget_stop("l03-overflow-before-convolution", 49);
    assert_eq!(
        lender.cause(),
        Some(&ConstructionChargeRefusal::LimitExceeded {
            site: ConstructionChargeSite::new(
                LOWERING,
                ConstructionChargeEvent::EmitConvolution,
                2
            ),
            category: ConstructionChargeCategory::Work,
            used: 44,
            requested: 6,
            limit: 49,
        })
    );
    assert_eq!(emitted_ids(&original), vec![0, 1]);
    assert_eq!(original.pending_inputs(), &[NodeId(1)]);
}

#[test]
fn b09_budget_before_the_recurrence() {
    let (original, lender) = budget_stop("l04-overflow-before-recurrence", 59);
    assert_eq!(
        lender.cause(),
        Some(&ConstructionChargeRefusal::LimitExceeded {
            site: ConstructionChargeSite::new(LOWERING, ConstructionChargeEvent::EmitRecurrence, 2),
            category: ConstructionChargeCategory::Work,
            used: 50,
            requested: 10,
            limit: 59,
        })
    );
    assert_eq!(emitted_ids(&original), vec![0, 1, 4294967294]);
    assert_eq!(original.next_id(), Some(u32::MAX));
}

#[test]
fn b10_the_semantic_overflow_wins_once_its_event_is_paid() {
    for (name, work, emitted) in [
        ("l03-overflow-before-convolution", 50, vec![0, 1]),
        ("l04-overflow-before-recurrence", 60, vec![0, 1, 4294967294]),
    ] {
        let mut lender = ConstructionBudget::new(ConstructionCharge {
            work,
            ..ConstructionBudget::DEFAULT_LIMITS
        });
        let (_, original, outcome) = lower(name, &mut lender);
        assert_eq!(
            outcome,
            Err(ConstructionInterrupted::Semantic { phase: LOWERING })
        );
        assert_eq!(original.refusal(), Some(&CompilerError::NodeIdOverflow));
        assert_eq!(emitted_ids(&original), emitted);
        assert_eq!(lender.cause(), None);
    }
}

#[test]
fn b06_one_cumulative_lender_through_validation_and_lowering() {
    let fixture = fixture("g01-valid-two-node");
    let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    let mut high = HighGraphConstruction::holding(fixture.high);
    ValidatedHighGraph::new(&mut high, &mut lender).expect("valid");
    assert_eq!(lender.usage(), limits(13, 0, 111, 0));
    let mut original = P01LoweringConstruction::new();
    lower_to_core(
        high.validated().expect("validated"),
        &mut original,
        &mut lender,
    )
    .expect("lowered");
    assert_eq!(lender.usage(), limits(32, 0, 248, 5));
}

#[test]
fn x03_panic_before_the_recurrence_keeps_the_convolution() {
    let at = ConstructionChargeSite::new(LOWERING, ConstructionChargeEvent::EmitRecurrence, 2);
    let mut lender = PanicAt::new(at, 1, 0x0003);
    let (_, original, outcome) = lower("l04-overflow-before-recurrence", &mut lender);
    assert_eq!(
        outcome,
        Err(ConstructionInterrupted::Panic { phase: LOWERING })
    );
    assert_eq!(lender.calls, 8);
    assert_eq!(lender.usage(), limits(12, 0, 50, 8));
    assert_eq!(emitted_ids(&original), vec![0, 1, 4294967294]);
    assert_eq!(original.progress(), Some(at));
    assert!(lender.raised.is_some());
    assert_eq!(
        original.panic_payload().map(|payload| payload.address()),
        lender.raised
    );
    assert!(original.lowered().is_none());
}

#[test]
fn a_nested_validation_stop_keeps_the_emitted_nodes_in_the_child() {
    // Enough for every lowering event of g01 (work 26) but not for its Core validation.
    let mut lender = ConstructionBudget::new(ConstructionCharge {
        work: 30,
        ..ConstructionBudget::DEFAULT_LIMITS
    });
    let (_, original, outcome) = lower("g01-valid-two-node", &mut lender);
    assert_eq!(
        outcome,
        Err(ConstructionInterrupted::Budget {
            phase: ConstructionPhase::CoreValidation
        })
    );
    let child = original.validation().expect("validation child");
    assert_eq!(child.nodes().len(), 2);
    assert_eq!(emitted_ids(&original), vec![0, 1]);
    assert_eq!(
        lender.cause().map(|cause| cause.site().phase),
        Some(ConstructionPhase::CoreValidation)
    );
    assert!(original.lowered().is_none());
}

#[test]
fn reentry_is_a_protocol_stop_with_no_effect() {
    let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
    let (_, high) = validated("g01-valid-two-node");
    let mut original = P01LoweringConstruction::new();
    let graph = high.validated().expect("validated");
    lower_to_core(graph, &mut original, &mut lender).expect("lowered");
    let usage = lender.usage();
    assert_eq!(
        lower_to_core(graph, &mut original, &mut lender),
        Err(ConstructionInterrupted::Protocol { phase: LOWERING })
    );
    assert_eq!(lender.usage(), usage);
    assert!(original.lowered().is_some());
}
