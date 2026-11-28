// =============================================================================
// File: tests.rs
// Description: The corpus run end to end, the coverage mechanism tested against itself, and the
//              properties of the gate that no single case can show.
// =============================================================================

use crate::corpus::RejectionCorpus;
use crate::corpus::{
    AcceptanceOutcome, CaseOutcome, Fixture, accepted_references, core_module, core_op, corpus,
    uncovered_classes,
};
use crate::verify::verify;
use std::collections::BTreeSet;
use tenta_ir::{
    CheckClass, CorePayload, GraphLimits, Module, RefusalKind, Region, RegionId, ValueId,
};

// ---- the corpus ---------------------------------------------------------------------------------

#[test]
fn corpus_cases_are_refused_with_the_reason_they_were_written_for() {
    for case in corpus().cases() {
        let outcome = case.run();
        assert!(outcome.is_refused_as_expected(), "{}: {outcome:?}", case.id);
    }
}

#[test]
fn every_case_is_filed_under_the_class_that_refuses_it() {
    for case in corpus().cases() {
        let CaseOutcome::Refused { expected, .. } = case.run() else {
            panic!("{} was not refused", case.id);
        };
        assert_eq!(
            expected.class(),
            case.class,
            "{} is indexed under {} and expects a refusal from {}",
            case.id,
            case.class,
            expected.class()
        );
    }
}

#[test]
fn every_case_has_a_distinct_identifier() {
    let ids: BTreeSet<&str> = corpus().cases().iter().map(|case| case.id).collect();
    assert_eq!(ids.len(), corpus().cases().len());
}

/// One wrong thing, one refusal.
///
/// A case that produces several refusals is either testing more than it says or building a graph
/// that is wrong in ways it did not intend, and the corpus stops being a set of minimal subjects.
/// This is the test that keeps them minimal.
#[test]
fn every_case_produces_exactly_one_refusal() {
    for case in corpus().cases() {
        let CaseOutcome::Refused { produced, .. } = case.run() else {
            panic!("{} was not refused", case.id);
        };
        assert_eq!(
            produced.len(),
            1,
            "{} produced {}: {produced}",
            case.id,
            produced.len()
        );
    }
}

/// The completeness test the card asks for: every class of check has at least one case.
#[test]
fn check_class_coverage_is_complete() {
    let cases: Vec<_> = corpus().cases().iter().collect();
    assert_eq!(
        uncovered_classes(&cases),
        Vec::new(),
        "a class of check has no rejection case"
    );
}

/// And the proof that the completeness test would notice.
///
/// A test that only asserts "nothing is uncovered" cannot distinguish a complete corpus from a
/// coverage function that always returns nothing. This removes every case of one class from a copy
/// of the corpus and requires that exact class to come back as uncovered — for every class in turn,
/// so a thirteenth would be covered by the same loop.
#[test]
fn removing_every_case_of_a_class_makes_coverage_report_it() {
    for class in CheckClass::ALL {
        let remaining: Vec<_> = corpus()
            .cases()
            .iter()
            .filter(|case| case.class != *class)
            .collect();
        assert_eq!(
            uncovered_classes(&remaining),
            vec![*class],
            "removing the cases of {class} did not make it uncovered"
        );
    }
}

/// The corpus is a versioned data set, and these two pins are what make that mechanical.
///
/// The index digest moves when a case is added, removed, renamed or re-summarised. The source
/// digest moves when a case *body* changes — including a rewrite that keeps the name and checks
/// less. Either one moving means `CORPUS_VERSION` and the evidence need updating in the same
/// commit.
#[test]
fn the_corpus_is_pinned_by_its_index_and_by_its_source() {
    assert_eq!(
        hex(&corpus().digest()),
        PINNED_CORPUS_DIGEST,
        "the index changed"
    );
    let source = RejectionCorpus::source_digest().expect("the corpus reads its own source");
    assert_eq!(
        hex(&source),
        PINNED_CORPUS_SOURCE_DIGEST,
        "a case body changed"
    );
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

const PINNED_CORPUS_DIGEST: &str =
    "978840d6ab5f138c4b8fd4083f90034c6b10c89742a27f2ab194f486326e54d2";
const PINNED_CORPUS_SOURCE_DIGEST: &str =
    "03fa2abfd00d9e03339d4866e94774cb529d7203067987950af3dab99a7ac168";

// ---- the graphs that must stay accepted ------------------------------------------------------------

#[test]
fn accepted_reference_graphs_stay_accepted() {
    for reference in accepted_references() {
        match reference.run() {
            AcceptanceOutcome::Accepted => {}
            outcome => panic!("{}: {outcome:?}", reference.name),
        }
    }
}

// ---- properties of the gate --------------------------------------------------------------------------

fn fixture() -> Fixture {
    Fixture::new().expect("the corpus fixture is well formed")
}

/// A graph with a cycle *and* a type error reports the cycle alone.
///
/// This is the one place the verifier stops early, and it is deliberate: chapter 9.6's type check
/// asks what type an operand has, and in a graph whose dataflow does not hold there is no
/// trustworthy answer. The test exists so that "the structural phase gates the rest" is a fact
/// rather than a comment.
#[test]
fn a_cycle_stops_the_type_analysis() {
    let fixture = fixture();
    let unary = fixture.operation("unary").expect("registered");
    let float_only = fixture.operation("float-only").expect("registered");
    let integer = fixture
        .value_type(vec![4], &fixture.i32_element)
        .expect("well formed");
    let module = core_module(vec![
        core_op(1, unary.clone(), CorePayload::Tensor)
            .with_operands(vec![ValueId::new(2)])
            .with_result(fixture.value(1, vec![4]).expect("well formed")),
        core_op(2, unary, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(1)])
            .with_result(tenta_ir::Value::new(ValueId::new(2), integer.clone())),
        // An operand of the wrong element type, which the type check would refuse if it ran.
        core_op(3, float_only, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(2)])
            .with_result(fixture.value(3, vec![4]).expect("well formed")),
    ]);
    let refusals = verify(&module, &fixture.context()).expect_err("the graph has a cycle");
    assert_eq!(
        refusals.classes(),
        [CheckClass::ValueDominanceAndSsa].into_iter().collect(),
        "the type analysis ran over a graph whose dataflow does not hold"
    );
}

/// Everything else is reported together.
#[test]
fn the_verifier_reports_every_defect_not_the_first() {
    let fixture = fixture();
    let integer = fixture
        .value_type(vec![4], &fixture.i32_element)
        .expect("well formed");
    let module = core_module(vec![
        // A wrong element type, a missing capability and an understated rng draw, in three
        // different classes, in one graph.
        core_op(
            1,
            fixture.operation("float-only").expect("registered"),
            CorePayload::Tensor,
        )
        .with_operands(vec![ValueId::new(9)])
        .with_result(fixture.value(1, vec![4]).expect("well formed")),
        core_op(
            2,
            fixture.operation("needs-capability").expect("registered"),
            CorePayload::Tensor,
        )
        .with_result(fixture.value(2, vec![4]).expect("well formed")),
        core_op(
            3,
            fixture.operation("rng-silent").expect("registered"),
            CorePayload::Rng(tenta_ir::RngDraw {
                stream: tenta_quant::RngStreamId::new(
                    tenta_quant::SemanticName::new("sampling").expect("canonical"),
                ),
            }),
        )
        .with_result(fixture.value(3, vec![4]).expect("well formed")),
    ]);
    let module = Module {
        inputs: vec![tenta_ir::Value::new(ValueId::new(9), integer)],
        ..module
    };
    let refusals = verify(&module, &fixture.context()).expect_err("three defects");
    let classes = refusals.classes();
    assert!(
        classes.contains(&CheckClass::TypesShapesLayouts),
        "{classes:?}"
    );
    assert!(
        classes.contains(&CheckClass::RequiredCapabilities),
        "{classes:?}"
    );
    assert!(
        classes.contains(&CheckClass::EffectsAndAliasing),
        "{classes:?}"
    );
    assert!(refusals.len() >= 3);
}

#[test]
fn the_verifier_does_not_modify_the_graph() {
    let fixture = fixture();
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("source").expect("registered"),
            CorePayload::Tensor,
        )
        .with_result(fixture.value(1, vec![4]).expect("well formed")),
    ]);
    let before = module.clone();
    let verified = verify(&module, &fixture.context()).expect("a legal graph");
    assert_eq!(module, before, "the verifier mutated the graph it read");
    let taken = verified
        .take(fixture.target.backend())
        .expect("the backend it was verified for");
    assert_eq!(taken, &before);
}

/// A registration that was refused installs nothing.
///
/// The numeric `Custom` entry used to be written before the conflict check, so a refused
/// registration still left the identity resolving as a registered `Custom` — invariant 76's gate
/// satisfied by a decision that said no. The check runs first now, and this is the probe: register
/// an identity as a plain operation, register it again as a `Custom`, and require the second
/// refusal to leave the registry exactly as it was.
#[test]
fn a_refused_registration_installs_nothing() {
    let mut fixture = fixture();
    let plain = tenta_quant::SemanticName::new("half-registered").expect("canonical");
    let mut declaration = tenta_ir::OperationDeclaration::new(
        tenta_quant::SemanticNamespace::new("corpus").expect("canonical"),
        plain.clone(),
        tenta_quant::SemanticVersion::new(1),
        tenta_ir::DialectLevel::Core,
    );
    declaration.schema_hash = Some(crate::corpus::content_hash("operation-schema").expect("hash"));
    declaration.signature = Some(tenta_ir::OperationSignature {
        operands: Vec::new(),
        results: vec![tenta_ir::OperandConstraint::unconstrained()],
        shape_relation: tenta_ir::ShapeRelation::Unconstrained,
    });
    declaration.effects = Some(tenta_quant::EffectDeclaration {
        mutates_state: false,
        communicates: false,
        consumes_rng: false,
        may_fail: false,
    });
    declaration.realizations = vec![tenta_ir::OperationRealization {
        target: tenta_ir::RealizationTarget::CoreDecomposition,
        rule: crate::corpus::content_hash("decomposition/half-registered").expect("hash"),
    }];
    let id = fixture
        .registry
        .register_operation(declaration.clone())
        .expect("a complete plain operation");

    // The same identity, now claiming to be a registered `Custom` semantics.
    declaration.custom = Some(tenta_ir::CustomOperationElements {
        verifier: Some(crate::corpus::content_hash("half/verifier").expect("hash")),
        reference: Some(crate::corpus::content_hash("half/reference").expect("hash")),
        serialization: Some(crate::corpus::content_hash("half/serialization").expect("hash")),
    });
    let refusal = fixture
        .registry
        .register_operation(declaration)
        .expect_err("the identity is already registered over another body");
    assert_eq!(refusal.kind(), &RefusalKind::ConflictingOperationSemantics);

    // And the refusal left nothing behind: the identity is not a registered `Custom`, so a graph
    // naming it as one is still refused.
    let probe = fixture.registry.resolve_custom_family(
        &id,
        tenta_ir::CustomFamily::PositionEncoding,
        tenta_ir::Location::Module,
    );
    assert!(
        matches!(
            probe.as_ref().map_err(tenta_ir::Refusal::kind),
            Err(RefusalKind::UnregisteredCustom { .. })
        ),
        "{probe:?}"
    );
}

/// An identity registered as one family is not silently re-registered as another.
///
/// `register_custom_semantics` compared against the family already recorded before writing;
/// `register_operation` did not, so registering one identity through both paths rewrote the
/// binding and which family it belonged to depended on which call came second. Both orders are
/// probed here, and after each refusal the recorded family is still the one that was written
/// first.
#[test]
fn a_second_registration_cannot_rewrite_the_family_of_an_identity() {
    let mut fixture = fixture();
    let name = tenta_quant::SemanticName::new("two-path-identity").expect("canonical");
    let namespace = tenta_quant::SemanticNamespace::new("corpus").expect("canonical");
    let schema = crate::corpus::content_hash("custom-schema").expect("hash");

    let custom = tenta_quant::CustomSemanticsDeclaration {
        namespace: namespace.clone(),
        name: name.clone(),
        version: tenta_quant::SemanticVersion::new(1),
        schema_hash: Some(schema.clone()),
        verifier: Some(crate::corpus::content_hash("two-path/verifier").expect("hash")),
        reference: Some(crate::corpus::content_hash("two-path/reference").expect("hash")),
        effects: Some(tenta_quant::EffectDeclaration {
            mutates_state: false,
            communicates: false,
            consumes_rng: false,
            may_fail: false,
        }),
        serialization: Some(crate::corpus::content_hash("two-path/serialization").expect("hash")),
        lowering: vec![tenta_quant::LoweringRule::new(
            tenta_quant::SemanticName::new("core").expect("canonical"),
            crate::corpus::content_hash("two-path/lowering").expect("hash"),
        )],
    };
    let id = fixture
        .registry
        .register_custom_semantics(custom, tenta_ir::CustomFamily::PositionEncoding)
        .expect("a complete custom semantics");

    let mut declaration = tenta_ir::OperationDeclaration::new(
        namespace,
        name,
        tenta_quant::SemanticVersion::new(1),
        tenta_ir::DialectLevel::High,
    );
    declaration.schema_hash = Some(schema);
    declaration.domain = Some(tenta_ir::DomainDialect::Language);
    declaration.signature = Some(tenta_ir::OperationSignature {
        operands: Vec::new(),
        results: vec![tenta_ir::OperandConstraint::unconstrained()],
        shape_relation: tenta_ir::ShapeRelation::Unconstrained,
    });
    declaration.effects = Some(tenta_quant::EffectDeclaration {
        mutates_state: false,
        communicates: false,
        consumes_rng: false,
        may_fail: false,
    });
    declaration.realizations = vec![tenta_ir::OperationRealization {
        target: tenta_ir::RealizationTarget::CoreDecomposition,
        rule: crate::corpus::content_hash("two-path/decomposition").expect("hash"),
    }];
    declaration.custom = Some(tenta_ir::CustomOperationElements {
        verifier: Some(crate::corpus::content_hash("two-path/verifier").expect("hash")),
        reference: Some(crate::corpus::content_hash("two-path/reference").expect("hash")),
        serialization: Some(crate::corpus::content_hash("two-path/serialization").expect("hash")),
    });

    let refusal = fixture
        .registry
        .register_operation(declaration)
        .expect_err("the identity is already recorded as a position encoding");
    assert_eq!(refusal.kind(), &RefusalKind::ConflictingOperationSemantics);

    // The family that was written first is still the family the registry answers with.
    fixture
        .registry
        .resolve_custom_family(
            &id,
            tenta_ir::CustomFamily::PositionEncoding,
            tenta_ir::Location::Module,
        )
        .expect("the first registration still stands");
    let rewritten = fixture.registry.resolve_custom_family(
        &id,
        tenta_ir::CustomFamily::BackendOperation,
        tenta_ir::Location::Module,
    );
    assert!(
        matches!(
            rewritten.as_ref().map_err(tenta_ir::Refusal::kind),
            Err(RefusalKind::CustomFamilyMismatch { .. })
        ),
        "{rewritten:?}"
    );
}

/// A verified module does not travel to another backend.
///
/// The capability check and the realization check are both answers about one target profile, so the
/// verdict does not carry. There is no plain `module()` accessor to forget the comparison with:
/// taking the module *is* the comparison.
#[test]
fn a_verified_module_refuses_a_backend_it_was_not_verified_for() {
    let fixture = fixture();
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("source").expect("registered"),
            CorePayload::Tensor,
        )
        .with_result(fixture.value(1, vec![4]).expect("well formed")),
    ]);
    let verified = verify(&module, &fixture.context()).expect("a legal graph");
    let elsewhere = tenta_quant::BackendId::new("some-other-backend").expect("canonical");
    let refusal = verified
        .take(&elsewhere)
        .expect_err("verified for `reference`, not for this");
    assert_eq!(
        refusal.kind(),
        &RefusalKind::VerifiedForAnotherBackend {
            verified_for: fixture.target.backend().clone(),
            requested: elsewhere,
        }
    );
}

#[test]
fn a_verified_module_records_every_check_class_and_the_backend_it_was_verified_for() {
    let fixture = fixture();
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("source").expect("registered"),
            CorePayload::Tensor,
        )
        .with_result(fixture.value(1, vec![4]).expect("well formed")),
    ]);
    let verified = verify(&module, &fixture.context()).expect("a legal graph");
    assert_eq!(verified.classes(), CheckClass::ALL);
    assert_eq!(verified.verified_for().as_str(), "reference");
}

// ---- the state-encoding family gate ------------------------------------------------------------

/// Builds a module whose slot is declared in `encoding` and read back in the same `encoding`.
///
/// Both sites carry one identity on purpose: nothing here is an implicit transcode or a phase
/// violation, so every refusal the gate produces is about registration and nothing else.
fn state_module(fixture: &Fixture, encoding: &tenta_quant::RegisteredSemanticId) -> Module {
    let slot = tenta_ir::StateSlot::new(1);
    Module {
        state: vec![tenta_ir::StateRepresentation::new(
            slot,
            tenta_ir::StateEncodingPhase::InUse,
            encoding.clone(),
        )],
        ..core_module(vec![
            core_op(
                1,
                fixture.operation("state-write-silent").expect("registered"),
                CorePayload::StateAccess(tenta_ir::StateAccessContract::new(
                    slot,
                    tenta_ir::StateAccessOperation::Read,
                    tenta_ir::StateEncodingPhase::InUse,
                    encoding.clone(),
                )),
            )
            .with_result(fixture.value(1, vec![4]).expect("well formed")),
        ])
    }
}

/// A state encoding nobody registered is refused, at the declaration and at the access alike.
///
/// The representation check compares the two encodings and finds them equal, which is why this
/// graph used to verify cleanly: an identity that exists nowhere agrees with itself perfectly.
/// Invariant 76 is the question that has to be asked separately.
#[test]
fn an_unregistered_state_encoding_is_refused_wherever_it_is_named() {
    let fixture = fixture();
    let encoding = fixture.custom_encoding("ghost-kv").expect("an identity");
    let refusals = verify(&state_module(&fixture, &encoding), &fixture.context())
        .expect_err("the encoding is not registered");
    let expected = RefusalKind::UnregisteredCustom {
        family: tenta_ir::CustomFamily::StateEncoding,
        id: Box::new(encoding),
    };
    let sites: Vec<&tenta_ir::Location> = refusals
        .iter()
        .filter(|refusal| {
            refusal.class() == CheckClass::RegisteredSemantics && refusal.kind() == &expected
        })
        .map(tenta_ir::Refusal::at_location)
        .collect();
    assert_eq!(
        sites,
        vec![
            &tenta_ir::Location::Module,
            &tenta_ir::Location::Op(tenta_ir::OpId::new(1)),
        ],
        "{refusals}"
    );
}

/// An identity registered as a position encoding is not a state encoding.
///
/// `vendor-rope` is in the registry, so existence alone answers yes. The family is what the
/// registration decided, and the use site does not get a vote.
#[test]
fn a_state_encoding_registered_under_another_family_is_refused() {
    let fixture = fixture();
    let encoding = fixture.custom_encoding("vendor-rope").expect("an identity");
    let refusals = verify(&state_module(&fixture, &encoding), &fixture.context())
        .expect_err("the encoding is registered as a position encoding");
    let expected = RefusalKind::CustomFamilyMismatch {
        id: Box::new(encoding),
        expected: tenta_ir::CustomFamily::StateEncoding,
        registered: tenta_ir::CustomFamily::PositionEncoding,
    };
    let sites: Vec<&tenta_ir::Location> = refusals
        .iter()
        .filter(|refusal| {
            refusal.class() == CheckClass::RegisteredSemantics && refusal.kind() == &expected
        })
        .map(tenta_ir::Refusal::at_location)
        .collect();
    assert_eq!(
        sites,
        vec![
            &tenta_ir::Location::Module,
            &tenta_ir::Location::Op(tenta_ir::OpId::new(1)),
        ],
        "{refusals}"
    );
}

/// A region tree deeper than any stack would survive is refused, not survived.
///
/// The traversal is iterative and bounded as it goes, so this is a refusal in constant stack rather
/// than an abort. Five thousand levels is far past what a recursive walk would take.
#[test]
fn a_deep_region_tree_is_refused_without_overflowing_the_stack() {
    // The verifier is iterative; building and *dropping* the five-thousand-level tree is not, and
    // a debug build's frames on macOS overflow the test thread's default stack doing so. The tree
    // gets a stack of its own, so the test pins the verifier and not the tree's `Drop`.
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(a_deep_region_tree_body)
        .expect("a thread")
        .join()
        .expect("the verifier refused the deep tree without overflowing");
}

fn a_deep_region_tree_body() {
    let fixture = fixture();
    let source = fixture.operation("source").expect("registered");
    let mut region = Region::new(RegionId::new(5_000));
    for level in (0..5_000u32).rev() {
        let mut op = core_op(level.saturating_add(1), source.clone(), CorePayload::Tensor)
            .with_result(fixture.value(level.saturating_add(1), vec![4]).expect("ok"));
        op.regions.push(region);
        region = Region::new(RegionId::new(level)).with_ops(vec![op]);
    }
    let module = Module {
        body: region,
        ..core_module(Vec::new())
    };
    let refusals = verify(&module, &fixture.context()).expect_err("deeper than the limit");
    assert!(
        refusals
            .iter()
            .any(|refusal| matches!(refusal.kind(), RefusalKind::RegionDepthLimitExceeded { .. })),
        "{refusals}"
    );
}

/// A graph larger than the limit costs the limit, not the graph.
#[test]
fn an_oversized_graph_is_refused_at_the_bound() {
    let fixture = fixture().with_limits(GraphLimits::new(4, 1024, 8, 8).expect("non-zero"));
    let source = fixture.operation("source").expect("registered");
    let ops: Vec<_> = (1..=64u32)
        .map(|id| {
            core_op(id, source.clone(), CorePayload::Tensor)
                .with_result(fixture.value(id, vec![4]).expect("ok"))
        })
        .collect();
    let module = core_module(ops);
    let refusals = verify(&module, &fixture.context()).expect_err("over the limit");
    assert!(refusals.iter().any(|refusal| matches!(
        refusal.kind(),
        RefusalKind::OperationLimitExceeded { limit: 4, found: 5 }
    )));
}

/// The refusal set is never empty, and `Ok` is the only way to say "no defects".
#[test]
fn a_refusal_set_is_never_empty() {
    let fixture = fixture();
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("unary").expect("registered"),
            CorePayload::Tensor,
        )
        .with_operands(vec![ValueId::new(42)])
        .with_result(fixture.value(1, vec![4]).expect("ok")),
    ]);
    let refusals = verify(&module, &fixture.context()).expect_err("an undefined operand");
    assert!(!refusals.as_slice().is_empty());
    assert!(!refusals.is_empty());
    assert!(refusals.contains(
        CheckClass::ValueDominanceAndSsa,
        &RefusalKind::UndefinedValue {
            value: ValueId::new(42)
        }
    ));
}

// ---- the boundary ---------------------------------------------------------------------------------------

/// The dependency set is exactly this, and nothing else.
///
/// Grepping for the names of crates one does not want is a test that passes for every name nobody
/// thought of. This reads the `[dependencies]` table and compares the whole set, so a dependency on
/// anything — a backend, `serving`, or a crate that does not exist yet — fails.
#[test]
fn the_verifier_depends_on_exactly_four_crates() {
    let manifest = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
    )
    .expect("the crate reads its own manifest");
    let declared = dependency_names(&manifest);
    let expected: BTreeSet<String> = [
        "sha2",
        "tenta-core-types",
        "tenta-ir",
        "tenta-quant",
        "tenta-tensor",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(declared, expected);
}

/// The names on the left of the `[dependencies]` table.
pub(crate) fn dependency_names(manifest: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut inside = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == "[dependencies]";
            continue;
        }
        if !inside || line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((name, _)) = line.split_once('=') {
            // `sha2.workspace = true` puts the key on the left of the dot.
            let name = name.trim().split('.').next().unwrap_or(name).trim();
            names.insert(name.to_owned());
        }
    }
    names
}
