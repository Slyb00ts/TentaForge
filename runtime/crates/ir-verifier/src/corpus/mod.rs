// =============================================================================
// File: corpus.rs
// Description: The rejection corpus: a versioned, executable set of deliberately wrong graphs,
//              each with the structured refusal it must produce and the rule it cites.
// Example: for case in corpus().cases() { assert!(case.run().is_refused_as_expected()); }
// =============================================================================

//! A verifier is worth exactly what it refuses.
//!
//! Each case here is a minimal graph, a registration or a lowering that must be refused, together
//! with the exact refusal it must produce — class, location and defect. A case that is *accepted*
//! fails; a case refused for a different reason fails; a case whose fixture cannot be built fails.
//!
//! The index is keyed by [`CheckClass`], the same closed list the verifier iterates, so a class
//! with no case is a failing test rather than a gap nobody notices.

use crate::verify::{VerificationContext, verify, verify_lowering};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use tenta_core_types::{
    CapabilityId, CapabilitySet, ContentHash, CoreError, DeviceId, SchemaId, Unsupported,
    UnsupportedReason, UnsupportedSubject,
};
use tenta_ir::{
    AttentionIndexSpec, AttentionMemorySpec, AttentionWindow, CheckClass, ChunkEquivalenceContract,
    CollectiveParticipation, CommunicatorId, CommunicatorMembership, ControlFlowKind,
    ConvolutionStateSpec, CorePayload, CrossAttentionCachePolicy, CrossAttentionMaskSpec,
    CrossAttentionProjectionSpec, CrossAttentionSpec, CustomAttentionMemoryId,
    CustomBackendOperation, CustomFamily, CustomOperationElements, CustomOperationId,
    CustomPositionEncodingId, DeltaUpdateRule, DenseKvSpec, DeterministicTieBreak, Dialect,
    DialectLevel, DomainDialect, EdgeExactness, EffectSet, EncoderOutputStateSchema,
    ErrorContractRef, ExpertCapacityPolicy, ExpertOverflowPolicy, ExpertSelectionSpec,
    FusionBoundary, GatingSpec, GraphLimits, HighPayload, HighSemanticSpec,
    IndexedSparseAttentionSpec, IndexedSparseDefect, IrRegistry, LayerAssignment,
    LayeredPositionEncoding, LinearRecurrentAttentionSpec, Location, LossyEdge, LoweringStep,
    LoweringWitness, Materialization, MidDecisions, MissingEffect, MissingOperationElement,
    MoERoutingSpec, ModalityInputContract, ModelOutputTransformPipeline, Module,
    MultimodalSequenceAssemblySpec, NormalizationSpec, NumericContractRef, NumericalLineageRoot,
    Op, OpId, OperandConstraint, OperationDeclaration, OperationPayload, OperationRealization,
    OperationSignature, OutputTransformOrderingVersion, OutputTransformStage,
    OutputTransformStageKind, ParticipantId, PatchLayoutSpec, PlaceholderContract, PlanTransform,
    PositionAxisMapping, PositionEncodingSpec, PositionScaling, RealizationTarget,
    RecomputeObstacle, RecurrenceSpec, RecurrentStateLayout, Refusal, RefusalKind, RefusalSet,
    Region, RegionId, ResourceRef, RngDraw, RotaryInterleave, RotaryPositionSpec,
    RouterNormalization, RouterScoreFunction, RuleCitation, ShapeRelation, ShardingSpec,
    SpecificationDefect, StateAccessContract, StateAccessOperation, StateEncodingPhase,
    StateRepresentation, StateSchemaRef, StateSlot, TargetDialect, TargetPayload, TargetProfile,
    TokenId, Value, ValueId, ValueRole, ValueType,
};
use tenta_quant::{
    AlgorithmicSemantics, BackendId, CustomSemanticsDeclaration, EffectDeclaration, ElementType,
    FloatType, IntegerType, LoweringRule, NumericError, NumericRegistry, RegisteredSemantic,
    RegisteredSemanticId, RngStreamId, SemanticBody, SemanticName, SemanticNamespace,
    SemanticVersion, standard_alias,
};
use tenta_tensor::{
    AxisName, DimExpr, DimSymbol, LogicalLayout, RaggedShape, Shape, ShapeExpr, TensorTypeDraft,
};

/// The version of the corpus as a data set.
///
/// Bumped whenever a case is added, removed or changed. Two pins make that mechanical rather than a
/// promise: [`RejectionCorpus::digest`] over the index, and a hash of the source of the corpus
/// itself, because a digest over `(id, class)` alone would not move if a case's *body* were
/// rewritten to test less than its name says.
pub const CORPUS_VERSION: u32 = 4;

/// What running one case produced.
#[derive(Clone, Debug)]
pub enum CaseOutcome {
    /// The subject was refused. Both what came back and what was expected are here, so the failure
    /// message of a case that regressed says which refusal replaced which.
    Refused {
        produced: RefusalSet,
        expected: Box<Refusal>,
    },
    /// The subject was accepted. Always a corpus failure: every case here exists to be refused.
    Accepted,
    /// The fixture could not be built. A corpus that cannot construct its own graph is broken, and
    /// this says so rather than quietly passing.
    Unbuildable(Box<Refusal>),
}

impl CaseOutcome {
    /// Whether the case was refused, and for exactly the reason it was written for.
    ///
    /// One refusal has to match all three of class, location and defect. Matching them across
    /// different refusals would pass a graph that produced the right class somewhere and the right
    /// defect somewhere else, which is the shape of a corpus that has stopped testing what it says.
    #[must_use]
    pub fn is_refused_as_expected(&self) -> bool {
        match self {
            Self::Refused { produced, expected } => produced.iter().any(|refusal| {
                refusal.class() == expected.class()
                    && refusal.at_location() == expected.at_location()
                    && refusal.kind() == expected.kind()
            }),
            Self::Accepted | Self::Unbuildable(_) => false,
        }
    }
}

/// One entry of the corpus.
#[derive(Clone, Copy)]
pub struct RejectionCase {
    /// The identifier, matching the acceptance criterion it satisfies.
    pub id: &'static str,
    /// The class of check that must refuse it.
    pub class: CheckClass,
    /// What the case is about, in one line.
    pub summary: &'static str,
    run: fn() -> CaseOutcome,
}

impl RejectionCase {
    /// Builds the minimal subject and runs it through the gate.
    #[must_use]
    pub fn run(&self) -> CaseOutcome {
        (self.run)()
    }

    /// The rules this case cites, taken from its class so the citation cannot drift from the check.
    #[must_use]
    pub const fn rules(&self) -> &'static [RuleCitation] {
        self.class.rules()
    }
}

/// The corpus as a data set.
pub struct RejectionCorpus {
    cases: &'static [RejectionCase],
}

impl RejectionCorpus {
    #[must_use]
    pub const fn cases(&self) -> &'static [RejectionCase] {
        self.cases
    }

    /// A domain-separated digest over the whole index: version, and every case's identifier, class
    /// and summary, in order.
    ///
    /// The summary is folded in because it is the only part of the index that says what the case is
    /// *about*. Without it, renaming nothing and rewriting a case to check something weaker would
    /// leave this value untouched — which is the shape of a pin that has stopped pinning. It is
    /// still only half the answer; see [`CORPUS_VERSION`] for the other half.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"tentaforge/rejection-corpus/2\0");
        hasher.update(CORPUS_VERSION.to_be_bytes());
        for case in self.cases {
            for field in [case.id, case.class.as_str(), case.summary] {
                hasher.update((field.len() as u64).to_be_bytes());
                hasher.update(field.as_bytes());
            }
        }
        hasher.finalize().into()
    }

    /// The digest of the source of the corpus itself.
    ///
    /// The index digest cannot see a case body. This can: it is the hash of the two files the cases
    /// live in, so weakening a graph a case builds moves it. The pair is what makes "versioned data
    /// set" true of the data and not only of the labels.
    #[must_use]
    pub fn source_digest() -> Option<[u8; 32]> {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/corpus");
        let mut hasher = Sha256::new();
        hasher.update(b"tentaforge/rejection-corpus-source/1\0");
        for name in ["mod.rs", "cases.rs"] {
            let body = std::fs::read(directory.join(name)).ok()?;
            hasher.update((body.len() as u64).to_be_bytes());
            hasher.update(&body);
        }
        Some(hasher.finalize().into())
    }
}

/// The classes with no case in the corpus.
///
/// The completeness test reads this. It takes the corpus as an argument rather than reaching for
/// the global one so that the mechanism itself can be tested: removing every case of a class from a
/// copy must report that class, and a test does exactly that.
#[must_use]
pub fn uncovered_classes(cases: &[&RejectionCase]) -> Vec<CheckClass> {
    let covered: BTreeSet<CheckClass> = cases.iter().map(|case| case.class).collect();
    CheckClass::ALL
        .iter()
        .filter(|class| !covered.contains(class))
        .copied()
        .collect()
}

/// The corpus.
#[must_use]
pub const fn corpus() -> RejectionCorpus {
    RejectionCorpus { cases: CASES }
}

/// What running one reference graph produced.
#[derive(Clone, Debug)]
pub enum AcceptanceOutcome {
    Accepted,
    /// The graph the verifier is supposed to accept was refused, and here is why.
    Refused(RefusalSet),
    Unbuildable(Box<Refusal>),
}

/// A graph that must stay accepted.
///
/// The rejection corpus alone can be satisfied by a verifier that refuses everything. This is the
/// other half: real graphs, including one shaped like the P01 decode layer, that have to keep
/// going through. It grows as models arrive.
#[derive(Clone, Copy)]
pub struct AcceptedReference {
    pub name: &'static str,
    pub summary: &'static str,
    run: fn() -> AcceptanceOutcome,
}

impl AcceptedReference {
    #[must_use]
    pub fn run(&self) -> AcceptanceOutcome {
        (self.run)()
    }
}

/// Every graph that must stay accepted.
#[must_use]
pub const fn accepted_references() -> &'static [AcceptedReference] {
    ACCEPTED
}

// =================================================================================================
// Fixtures
// =================================================================================================

fn numeric_refusal(defect: NumericError) -> Refusal {
    Refusal::at(
        CheckClass::RegisteredSemantics,
        Location::Specification,
        RefusalKind::RejectedByNumericRegistry {
            defect: Box::new(defect),
        },
    )
}

fn core_refusal(defect: CoreError) -> Refusal {
    numeric_refusal(NumericError::Core(defect))
}

fn tensor_refusal(defect: tenta_tensor::TensorError) -> Refusal {
    Refusal::at(
        CheckClass::TypesShapesLayouts,
        Location::Specification,
        RefusalKind::MalformedValueType {
            defect: Box::new(defect),
        },
    )
}

pub(crate) fn content_hash(tag: &str) -> Result<ContentHash, Refusal> {
    let domain = SchemaId::new("tf-p02-007-corpus", 1).map_err(core_refusal)?;
    let mut hasher = Sha256::new();
    hasher.update(tag.as_bytes());
    Ok(ContentHash::new(domain, hasher.finalize().into()))
}

fn semantic_name(text: &str) -> Result<SemanticName, Refusal> {
    SemanticName::new(text).map_err(numeric_refusal)
}

fn namespace() -> Result<SemanticNamespace, Refusal> {
    SemanticNamespace::new("corpus").map_err(numeric_refusal)
}

fn layout(rank: usize) -> Result<LogicalLayout, Refusal> {
    let mut axes = Vec::with_capacity(rank);
    for index in 0..rank {
        axes.push(AxisName::new(&format!("a{index}")).map_err(tensor_refusal)?);
    }
    LogicalLayout::new(axes).map_err(tensor_refusal)
}

fn named_layout(names: &[&str]) -> Result<LogicalLayout, Refusal> {
    let mut axes = Vec::with_capacity(names.len());
    for name in names {
        axes.push(AxisName::new(name).map_err(tensor_refusal)?);
    }
    LogicalLayout::new(axes).map_err(tensor_refusal)
}

/// The shared fixture: a registry with the standard formats and the operations these cases use, a
/// target profile, and the element types and encodings the graphs are written in.
pub(crate) struct Fixture {
    pub(crate) registry: IrRegistry,
    pub(crate) target: TargetProfile,
    limits: GraphLimits,
    pub(crate) f32_element: ElementType,
    pub(crate) i32_element: ElementType,
    encoding_at_rest: RegisteredSemanticId,
    encoding_in_use: RegisteredSemanticId,
}

impl Fixture {
    pub(crate) fn new() -> Result<Self, Refusal> {
        let numeric = NumericRegistry::with_standard_formats().map_err(numeric_refusal)?;
        let f32_id = standard_alias(&numeric, "fp32").map_err(numeric_refusal)?;
        let i32_id = standard_alias(&numeric, "int32").map_err(numeric_refusal)?;
        let mut registry = IrRegistry::new(numeric);

        let encoding_at_rest =
            register_custom_encoding(&mut registry, "kv-at-rest", 1, CustomFamily::StateEncoding)?;
        let encoding_in_use =
            register_custom_encoding(&mut registry, "kv-in-use", 1, CustomFamily::StateEncoding)?;
        // Registered as a position encoding, so that using it as an attention memory is a family
        // mismatch and not merely "unregistered".
        register_custom_encoding(
            &mut registry,
            "vendor-rope",
            1,
            CustomFamily::PositionEncoding,
        )?;
        for name in [
            "decay",
            "gate",
            "rms-norm",
            "delta-rule",
            "encoder-output",
            "cross-kv",
            "router-score",
            "router-normalization",
            "index-builder",
            "latent-projection",
            "compressor",
            "image-encoder",
            "audio-encoder",
            "logit-scale",
            "softcap",
            "suppression",
            "repetition-penalty",
            "temperature",
            "q4-k",
        ] {
            register_referenced(&mut registry, name, "semantics")?;
        }
        for name in [
            "indexed-kv",
            "conv-state",
            "recurrent-state",
            "latent-kv",
            "compressive-kv",
        ] {
            register_referenced(&mut registry, name, "state-schema")?;
        }

        let capabilities = CapabilitySet::new();
        let target = TargetProfile::new(
            backend()?,
            DeviceId::new(1).map_err(core_refusal)?,
            TargetDialect::CpuVector,
            capabilities,
        );

        let mut fixture = Self {
            registry,
            target,
            limits: GraphLimits::STRICT,
            f32_element: ElementType::Float(FloatType::new(f32_id)),
            i32_element: ElementType::Integer(IntegerType::new(i32_id)),
            encoding_at_rest,
            encoding_in_use,
        };
        fixture.register_operations()?;
        Ok(fixture)
    }

    pub(crate) fn context(&self) -> VerificationContext<'_> {
        VerificationContext::new(&self.registry, &self.target, self.limits)
    }

    pub(crate) fn with_limits(mut self, limits: GraphLimits) -> Self {
        self.limits = limits;
        self
    }

    /// The identity `register_custom_encoding` files a name under, whether or not it was registered.
    ///
    /// Naming an encoding is not registering one, and a graph can name whatever it likes. This is
    /// how a case names an identity the registry never saw, and how it names one the registry saw
    /// under another family.
    pub(crate) fn custom_encoding(&self, name: &str) -> Result<RegisteredSemanticId, Refusal> {
        Ok(RegisteredSemanticId::new(
            namespace()?,
            semantic_name(name)?,
            SemanticVersion::new(1),
            content_hash("custom-schema")?,
        ))
    }

    pub(crate) fn operation(&self, name: &str) -> Result<RegisteredSemanticId, Refusal> {
        Ok(RegisteredSemanticId::new(
            namespace()?,
            semantic_name(name)?,
            SemanticVersion::new(1),
            content_hash("operation-schema")?,
        ))
    }

    fn register_operations(&mut self) -> Result<(), Refusal> {
        let unconstrained = || OperationSignature {
            operands: vec![OperandConstraint::unconstrained()],
            results: vec![OperandConstraint::unconstrained()],
            shape_relation: ShapeRelation::Unconstrained,
        };
        let source = || OperationSignature {
            operands: Vec::new(),
            results: vec![OperandConstraint::unconstrained()],
            shape_relation: ShapeRelation::Unconstrained,
        };
        let pure = EffectDeclaration {
            mutates_state: false,
            communicates: false,
            consumes_rng: false,
            may_fail: false,
        };

        self.declare("source", DialectLevel::Core, source(), pure, |_| {})?;
        self.declare("unary", DialectLevel::Core, unconstrained(), pure, |_| {})?;
        self.declare(
            "binary-equal",
            DialectLevel::Core,
            OperationSignature {
                operands: vec![
                    OperandConstraint::unconstrained(),
                    OperandConstraint::unconstrained(),
                ],
                results: vec![OperandConstraint::unconstrained()],
                shape_relation: ShapeRelation::AllOperandsEqual,
            },
            pure,
            |_| {},
        )?;
        let f32_element = self.f32_element.clone();
        self.declare(
            "float-only",
            DialectLevel::Core,
            OperationSignature {
                operands: vec![OperandConstraint::of_element(f32_element)],
                results: vec![OperandConstraint::unconstrained()],
                shape_relation: ShapeRelation::Unconstrained,
            },
            pure,
            |_| {},
        )?;
        let f32_result = self.f32_element.clone();
        self.declare(
            "float-result",
            DialectLevel::Core,
            OperationSignature {
                operands: Vec::new(),
                results: vec![OperandConstraint::of_element(f32_result)],
                shape_relation: ShapeRelation::Unconstrained,
            },
            pure,
            |_| {},
        )?;
        self.declare(
            "batch-major",
            DialectLevel::Core,
            OperationSignature {
                operands: vec![
                    OperandConstraint::unconstrained()
                        .with_layout(named_layout(&["batch", "dim"])?),
                ],
                results: vec![OperandConstraint::unconstrained()],
                shape_relation: ShapeRelation::Unconstrained,
            },
            pure,
            |_| {},
        )?;
        self.declare(
            "state-append",
            DialectLevel::Core,
            unconstrained(),
            EffectDeclaration {
                mutates_state: true,
                ..pure
            },
            |_| {},
        )?;
        self.declare(
            "state-write",
            DialectLevel::Core,
            source(),
            EffectDeclaration {
                mutates_state: true,
                ..pure
            },
            |_| {},
        )?;
        self.declare(
            "state-write-silent",
            DialectLevel::Core,
            source(),
            pure,
            |_| {},
        )?;
        self.declare("rng-silent", DialectLevel::Core, source(), pure, |_| {})?;
        self.declare(
            "collective",
            DialectLevel::Core,
            source(),
            EffectDeclaration {
                communicates: true,
                ..pure
            },
            |_| {},
        )?;
        self.declare(
            "async-source",
            DialectLevel::Core,
            source(),
            pure,
            |declaration| declaration.asynchronous = true,
        )?;
        let capability =
            CapabilityId::new("tentaforge", "matrix-cores", 1).map_err(core_refusal)?;
        self.declare("needs-capability", DialectLevel::Core, source(), pure, {
            move |declaration: &mut OperationDeclaration| {
                declaration.required_capabilities.insert(capability.clone());
            }
        })?;
        self.declare("mid", DialectLevel::Mid, source(), pure, |_| {})?;
        self.declare(
            "mid-rng",
            DialectLevel::Mid,
            source(),
            EffectDeclaration {
                consumes_rng: true,
                ..pure
            },
            |_| {},
        )?;
        self.declare(
            "mid-collective",
            DialectLevel::Mid,
            source(),
            EffectDeclaration {
                communicates: true,
                ..pure
            },
            |_| {},
        )?;
        self.declare(
            "target-op",
            DialectLevel::Target,
            source(),
            pure,
            |declaration| declaration.target_family = Some(TargetDialect::CpuVector),
        )?;
        self.declare("high", DialectLevel::High, source(), pure, |declaration| {
            declaration.domain = Some(DomainDialect::Language);
        })?;
        self.declare(
            "high-state",
            DialectLevel::High,
            source(),
            EffectDeclaration {
                mutates_state: true,
                ..pure
            },
            |declaration| declaration.domain = Some(DomainDialect::Language),
        )?;
        self.declare(
            "high-multimodal",
            DialectLevel::High,
            source(),
            pure,
            |declaration| declaration.domain = Some(DomainDialect::Multimodal),
        )?;

        // An operation only one other backend claims natively, and which nothing decomposes.
        let other = BackendId::new("other-backend").map_err(numeric_refusal)?;
        let realization = OperationRealization {
            target: RealizationTarget::NativeRegion(other),
            rule: content_hash("native-region")?,
        };
        let mut declaration = OperationDeclaration::new(
            namespace()?,
            semantic_name("high-native-elsewhere")?,
            SemanticVersion::new(1),
            DialectLevel::High,
        );
        declaration.schema_hash = Some(content_hash("operation-schema")?);
        declaration.domain = Some(DomainDialect::Language);
        declaration.signature = Some(source());
        declaration.effects = Some(pure);
        declaration.realizations = vec![realization];
        self.registry.register_operation(declaration)?;
        Ok(())
    }

    fn declare(
        &mut self,
        name: &str,
        level: DialectLevel,
        signature: OperationSignature,
        effects: EffectDeclaration,
        adjust: impl FnOnce(&mut OperationDeclaration),
    ) -> Result<RegisteredSemanticId, Refusal> {
        let mut declaration = OperationDeclaration::new(
            namespace()?,
            semantic_name(name)?,
            SemanticVersion::new(1),
            level,
        );
        declaration.schema_hash = Some(content_hash("operation-schema")?);
        declaration.signature = Some(signature);
        declaration.effects = Some(effects);
        declaration.realizations = vec![OperationRealization {
            target: RealizationTarget::CoreDecomposition,
            rule: content_hash(&format!("decomposition/{name}"))?,
        }];
        adjust(&mut declaration);
        self.registry.register_operation(declaration)
    }

    pub(crate) fn value_type(
        &self,
        dims: Vec<u64>,
        element: &ElementType,
    ) -> Result<ValueType, Refusal> {
        ValueType::new(
            TensorTypeDraft {
                shape: ShapeExpr::Static(Shape::new(dims.clone())),
                element: element.clone(),
                logical_layout: layout(dims.len())?,
                sparsity: None,
            },
            self.registry.numeric(),
        )
    }

    pub(crate) fn value(&self, id: u32, dims: Vec<u64>) -> Result<Value, Refusal> {
        Ok(Value::new(
            ValueId::new(id),
            self.value_type(dims, &self.f32_element)?,
        ))
    }
}

fn backend() -> Result<BackendId, Refusal> {
    BackendId::new("reference").map_err(numeric_refusal)
}

fn register_custom_encoding(
    registry: &mut IrRegistry,
    name: &str,
    version: u32,
    family: CustomFamily,
) -> Result<RegisteredSemanticId, Refusal> {
    let declaration = CustomSemanticsDeclaration {
        namespace: namespace()?,
        name: semantic_name(name)?,
        version: SemanticVersion::new(version),
        schema_hash: Some(content_hash("custom-schema")?),
        verifier: Some(content_hash(&format!("{name}/verifier"))?),
        reference: Some(content_hash(&format!("{name}/reference"))?),
        effects: Some(EffectDeclaration {
            mutates_state: false,
            communicates: false,
            consumes_rng: false,
            may_fail: false,
        }),
        serialization: Some(content_hash(&format!("{name}/serialization"))?),
        lowering: vec![LoweringRule::new(
            semantic_name("core")?,
            content_hash(&format!("{name}/lowering"))?,
        )],
    };
    registry.register_custom_semantics(declaration, family)
}

/// Registers the plain semantics chapter 9.1's specifications name — a decay rule, a router score,
/// a state schema, an output transform.
///
/// They are `Algorithmic` entries: not formats, not operations, and not `Custom`. Every one is
/// resolved during verification, so a fixture that forgets one produces a refusal rather than a
/// pass.
fn register_referenced(
    registry: &mut IrRegistry,
    name: &str,
    schema_tag: &str,
) -> Result<(), Refusal> {
    let id = RegisteredSemanticId::new(
        namespace()?,
        semantic_name(name)?,
        SemanticVersion::new(1),
        content_hash(schema_tag)?,
    );
    let body = SemanticBody::Algorithmic(AlgorithmicSemantics::new(
        content_hash(&format!("{name}/parameters"))?,
        content_hash(&format!("{name}/reference"))?,
    ));
    registry.register_semantics(RegisteredSemantic::new(id, body))
}

pub(crate) fn core_op(id: u32, semantics: RegisteredSemanticId, payload: CorePayload) -> Op {
    Op::new(
        OpId::new(id),
        semantics,
        OperationPayload::Core(Box::new(payload)),
    )
}

pub(crate) fn core_module(ops: Vec<Op>) -> Module {
    Module {
        body: Region::new(RegionId::new(0)).with_ops(ops),
        ..Module::empty(Dialect::Core)
    }
}

fn high_module(domain: DomainDialect, ops: Vec<Op>) -> Module {
    Module {
        body: Region::new(RegionId::new(0)).with_ops(ops),
        ..Module::empty(Dialect::High(domain))
    }
}

fn high_op(
    id: u32,
    semantics: RegisteredSemanticId,
    domain: DomainDialect,
    spec: Option<HighSemanticSpec>,
) -> Op {
    Op::new(
        OpId::new(id),
        semantics,
        OperationPayload::High(Box::new(HighPayload {
            domain,
            spec,
            custom_backend: None,
        })),
    )
}

fn refused(module: &Module, fixture: &Fixture, expected: Refusal) -> CaseOutcome {
    match verify(module, &fixture.context()) {
        Ok(_) => CaseOutcome::Accepted,
        Err(produced) => CaseOutcome::Refused {
            produced,
            expected: Box::new(expected),
        },
    }
}

macro_rules! case_fn {
    ($name:ident, $body:expr) => {
        fn $name() -> CaseOutcome {
            fn inner() -> Result<CaseOutcome, Refusal> {
                $body
            }
            match inner() {
                Ok(outcome) => outcome,
                Err(refusal) => CaseOutcome::Unbuildable(Box::new(refusal)),
            }
        }
    };
}

mod cases;

use cases::{ACCEPTED, CASES};
