// =============================================================================
// File: bundle-extension-flow.rs
// Description: Chapter 39.1 end to end over a frozen model: canonical names, the manifest that
//              binds them, the signed envelope, the loader, and the High IR the architecture
//              builder produces.
// Example: cargo run --release -p tenta-model-runtime --features fixture --example bundle-extension-flow -- --model model.gguf
// =============================================================================

//! ```text
//! loader maps weights to canonical names
//! → ModelBundleManifest binds the target, auxiliaries, tokenizer/processors and compatibility fingerprint
//! → the component manifest describes the version and state schema
//! → architecture builder creates High IR
//! → verifier confirms the semantics
//! ```
//!
//! Every arrow above is a call below, over the real bytes of a frozen model rather than over a
//! fixture. The last two are `tenta-architectures` and `tenta-compiler`: `build_high_graph` returns
//! a `ValidatedHighGraph`, which is the verifier's answer, and `lower_to_core` is what the plan
//! layer consumes.
//!
//! It also prints the two digests chapter 19 keeps apart, and then re-runs the whole thing with the
//! target's artifact re-declared as safetensors carrying the same canonical weights — showing the
//! body hash move and the bundle fingerprint stay put.

use std::collections::BTreeSet;
use std::env;
use std::io;
use tenta_architectures::{P01Architecture, P01ArchitectureConstruction, P01HighGraphConstruction};
use tenta_compiler::{P01LoweringConstruction, lower_to_core};
use tenta_core_types::SecureTimestamp;
use tenta_graph::{
    ConstructionBudget, ConstructionCharge, ConstructionCharges, ConstructionInterrupted,
    ConstructionPhase,
};
use tenta_ir::{
    LayerAssignment, LayeredPositionEncoding, ModelOutputTransformPipeline,
    OutputTransformOrderingVersion, OutputTransformStage, OutputTransformStageKind,
    PositionEncodingSpec, PositionScaling, RotaryInterleave, RotaryPositionSpec, StateSchemaRef,
};
use tenta_kernels::fixture::KeyedDigestVerifier;
use tenta_kernels::{ProducerIdentity, PublisherIdentity, SignatureAlgorithm, SignerKeyId};
use tenta_model_formats::{FrozenModelProfile, GgufDocument, GgufLimits};
use tenta_model_runtime::fixture::fixture_hash;
use tenta_model_runtime::{
    ArtifactProvenance, ArtifactSignature, ArtifactStage, BundleCompatibilityContract,
    BundleLoader, BundlePolicyClass, BundleSchemaVersion, BundleSignature, BundleSignaturePolicy,
    BundleSignatureScope, CanonicalTensorMapping, CanonicalTensorName, ComponentArtifactSet,
    ComponentId, ComponentKind, ComponentRelation, GgufWeightSource, ManifestStage, MappedStage,
    ModelBundleComponentEdge, ModelBundleId, ModelBundleManifest, ModelBundleVersion,
    ModelComponentRef, ModelGraphBuildInput, ModelGraphBuildTarget, ModelGraphBuilder,
    ModelGraphCauseView, ModelGraphConstruction, ModelLoadBudget, ModelLoadCauseView,
    ModelLoadInterrupted, ModelMappingInput, ProcessorComponentContract, RegistryStage,
    ResolvedComponentArtifact, RoleRegistry, ServingMode, SignedModelBundleEnvelope,
    SignerCertificateRef, TargetModelProfile, TokenizerComponentContract, WeightArtifactBinding,
    WeightArtifactFormat, WeightArtifactSource,
};
use tenta_quant::{RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion};
use tenta_tokenizer::TokenizerContract;

/// This caller's explicit construction limits (TF-P02-023 decision D4; charge table section 8),
/// used by both of its loads: the standalone `from_gguf` before the tokenizer contract, and the
/// Graph-purpose load (artifact, bind, registry, mapping, then the builder's `from_gguf` →
/// `build_high_graph(1)` → validation → `lower_to_core` → validation) on one `ModelLoadBudget`.
/// Measured on the frozen Bielik 11B file this example names (2026-10-03, after the GGUF reader
/// fix): the Graph-purpose load charges (18177, 108386, 10242296, 5232) and the standalone
/// `from_gguf` (615, 10738, 4864950, 0); the work limit is 6.2 times the larger. Only Work is
/// raised; it is a finite bound, not a grant.
const CONSTRUCTION_LIMITS: ConstructionCharge = ConstructionCharge {
    work: 64_000_000,
    ..ConstructionBudget::DEFAULT_LIMITS
};

/// The retained cause of the standalone `from_gguf`, read through its owner: the lender for a
/// budget stop, the construction for a typed refusal or a raw panic payload.
fn helper_cause(
    stop: ConstructionInterrupted,
    budget: &ConstructionBudget,
    refusal: Option<&dyn std::fmt::Debug>,
    panicked: bool,
) -> String {
    match (stop, budget.cause(), refusal) {
        (ConstructionInterrupted::Budget { .. }, Some(cause), _) => format!("{cause:?}"),
        (ConstructionInterrupted::Semantic { .. }, _, Some(refusal)) => format!("{refusal:?}"),
        (ConstructionInterrupted::Panic { phase }, ..) if panicked => {
            format!("a panic was retained in the {phase:?} construction")
        }
        (stop, ..) => format!("{stop:?}"),
    }
}

/// The P01 helper constructions the builder fills, each retained before its helper runs.
struct P01BuildPartial {
    architecture: P01ArchitectureConstruction,
    high: P01HighGraphConstruction,
    lowering: P01LoweringConstruction,
}

/// The builder's typed refusal. It owns no copy of a helper's cause: a helper stop selects the
/// helper construction in the partial that retains the original typed error or raw payload.
#[derive(Debug)]
enum P01BuildRefusal {
    /// One of the three things chapter 39.1 says reach the builder was empty.
    Precondition(&'static str),
    /// A nested helper stopped with a semantic refusal, a panic or a protocol stop; its own
    /// construction in the partial holds the cause.
    Helper { phase: ConstructionPhase },
}

/// The architecture builder, as the common path's last stage.
struct P01Builder<'document> {
    document: &'document GgufDocument,
    profile: FrozenModelProfile,
}

type P01Target<'a> = ModelGraphBuildTarget<'a, P01BuildPartial, (usize, usize), P01BuildRefusal>;

/// Rule R7: a nested helper's budget stop is passed on as the same lender cause; any other stop
/// deposits the selector of the helper construction that retains it.
fn helper_stop(stop: ConstructionInterrupted, target: &mut P01Target<'_>) -> ModelLoadInterrupted {
    match stop {
        ConstructionInterrupted::Budget { phase } => ModelLoadInterrupted::Budget { phase },
        ConstructionInterrupted::Semantic { phase }
        | ConstructionInterrupted::Panic { phase }
        | ConstructionInterrupted::Protocol { phase } => {
            target.deposit_refusal(P01BuildRefusal::Helper { phase });
            ModelLoadInterrupted::Builder { phase }
        }
    }
}

fn precondition(
    reason: &'static str,
    phase: ConstructionPhase,
    target: &mut P01Target<'_>,
) -> ModelLoadInterrupted {
    target.deposit_refusal(P01BuildRefusal::Precondition(reason));
    ModelLoadInterrupted::Builder { phase }
}

impl ModelGraphBuilder for P01Builder<'_> {
    type Source = GgufWeightSource;
    type Partial = P01BuildPartial;
    type Graph = (usize, usize);
    type Refusal = P01BuildRefusal;

    fn build(
        &mut self,
        input: ModelGraphBuildInput<'_, GgufWeightSource>,
        target: &mut P01Target<'_>,
    ) -> Result<(), ModelLoadInterrupted> {
        // The three inputs are the three things chapter 39.1 says reach the builder, and all three
        // are checked rather than accepted and dropped: the mapping must have resolved something,
        // the artifact must have declared its configuration, and the component must have declared
        // the state schema the model keeps.
        let build = ConstructionPhase::Build;
        if input.resolved().is_empty() {
            return Err(precondition(
                "the canonical mapping resolved nothing",
                build,
                target,
            ));
        }
        if input.metadata().is_empty() {
            return Err(precondition(
                "the artifact declared no metadata",
                build,
                target,
            ));
        }
        if input.state_schema().is_empty() {
            return Err(precondition(
                "the component declared no state schema",
                build,
                target,
            ));
        }
        // Every helper writes into its construction in the retained partial and charges the same
        // cumulative lender of the load.
        let (partial, charges) = target.partial_and_charges();
        let reply = P01Architecture::from_gguf(
            self.document,
            self.profile,
            &mut partial.architecture,
            charges,
        );
        if let Err(stop) = reply {
            return Err(helper_stop(stop, target));
        }
        let (partial, charges) = target.partial_and_charges();
        let Some(architecture) = partial.architecture.architecture() else {
            return Err(precondition(
                "the completed architecture is absent",
                ConstructionPhase::Architecture,
                target,
            ));
        };
        let reply = architecture.build_high_graph(1, &mut partial.high, charges);
        if let Err(stop) = reply {
            return Err(helper_stop(stop, target));
        }
        let (partial, charges) = target.partial_and_charges();
        let Some(high) = partial.high.validated() else {
            return Err(precondition(
                "the validated High graph is absent",
                ConstructionPhase::HighValidation,
                target,
            ));
        };
        let reply = lower_to_core(high, &mut partial.lowering, charges);
        if let Err(stop) = reply {
            return Err(helper_stop(stop, target));
        }
        let partial = target.partial();
        let counts = match (partial.high.validated(), partial.lowering.lowered()) {
            (Some(high), Some(core)) => (high.nodes().len(), core.graph.nodes().len()),
            _ => {
                return Err(precondition(
                    "the lowered program is absent",
                    ConstructionPhase::CoreLowering,
                    target,
                ));
            }
        };
        target.deposit_result(counts);
        Ok(())
    }
}

/// The retained first cause of the Graph-purpose load, selected from its one owner: the body's
/// typed refusal or the lender's cause, or the helper construction a builder refusal selects.
fn graph_cause(construction: &ModelGraphConstruction<P01Builder<'_>>) -> String {
    let partial = construction.partial();
    match construction.cause() {
        Some(ModelGraphCauseView::Builder(P01BuildRefusal::Precondition(reason))) => {
            (*reason).to_owned()
        }
        Some(ModelGraphCauseView::Builder(P01BuildRefusal::Helper { phase })) => {
            let retained = match phase {
                ConstructionPhase::Architecture => partial
                    .architecture
                    .refusal()
                    .map(|refusal| format!("{refusal:?}")),
                ConstructionPhase::HighGraph | ConstructionPhase::HighValidation => partial
                    .high
                    .refusal()
                    .map(|refusal| format!("{refusal:?}"))
                    // The nested validation's `GraphError`, borrowed from the child that holds it.
                    .or_else(|| {
                        partial
                            .high
                            .graph_refusal()
                            .map(|refusal| format!("{refusal:?}"))
                    }),
                _ => partial
                    .lowering
                    .refusal()
                    .map(|refusal| format!("{refusal:?}"))
                    // The nested validation's `GraphError`, borrowed from the child that holds it.
                    .or_else(|| {
                        partial
                            .lowering
                            .invalid_lowered_graph()
                            .map(|refusal| format!("{refusal:?}"))
                    }),
            };
            retained.unwrap_or_else(|| {
                format!("a panic or protocol stop was retained in the {phase:?} construction")
            })
        }
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Refusal(refusal))) => {
            refusal.to_string()
        }
        Some(ModelGraphCauseView::Body(ModelLoadCauseView::Budget(cause))) => format!("{cause:?}"),
        Some(ModelGraphCauseView::Body(cause)) => format!("{cause:?}"),
        None => String::from("the load stopped without a retained cause"),
    }
}

fn main() -> std::process::ExitCode {
    let mut read_pending: Option<tenta_model_formats::GgufReadConstruction<io::Empty>> = None;
    let mut read_reply: Option<tenta_model_formats::GgufReadOutcome<io::Empty>> = None;
    let mut original: Option<
        tenta_tokenizer::TokenizerConstructionOutcome<
            tenta_model_formats::GgufReadReady<io::Empty>,
        >,
    > = None;
    // The standalone architecture read's own lender and retained construction, held for the run.
    let mut early_budget = ConstructionBudget::new(CONSTRUCTION_LIMITS);
    let mut early_architecture = P01ArchitectureConstruction::new();
    let outcome = (|| -> io::Result<()> {
        let model = argument("--model")?;
        let profile = FrozenModelProfile::BielikQ4Km;
        let path = std::path::Path::new(&model).to_path_buf();
        read_pending = Some(tenta_model_formats::GgufReadConstruction::holding(
            tenta_model_formats::GgufReadInput::Path { path },
            GgufLimits::default(),
        ));
        let body = read_pending
            .as_mut()
            .ok_or_else(|| io::Error::other("the original GGUF read construction is absent"))?;
        if GgufDocument::read(body, None).is_err() {
            return Err(io::Error::other("the original GGUF read did not complete"));
        }
        let Some(body) = read_pending.take() else {
            return Err(io::Error::other(
                "the original GGUF read construction is absent",
            ));
        };
        read_reply = Some(body.into_ready());
        match read_reply.take() {
            Some(tenta_model_formats::GgufReadOutcome::Ready(document)) => {
                original = Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(
                    tenta_tokenizer::TokenizerConstruction::prepare(
                        document,
                        profile,
                        tenta_tokenizer::TokenizerConstructionPurpose::ContractOnly,
                    ),
                ))
            }
            reply => {
                read_reply = reply;
                return Err(io::Error::other("the original GGUF read did not complete"));
            }
        }
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
            original.as_ref()
        else {
            return Err(io::Error::other("the original contract body is absent"));
        };
        let document = body.source().document();
        P01Architecture::from_gguf(
            document,
            profile,
            &mut early_architecture,
            &mut early_budget,
        )
        .map_err(|stop| {
            io::Error::other(helper_cause(
                stop,
                &early_budget,
                early_architecture
                    .refusal()
                    .map(|refusal| refusal as &dyn std::fmt::Debug),
                early_architecture.panic_payload().is_some(),
            ))
        })?;
        let architecture = early_architecture
            .architecture()
            .ok_or_else(|| io::Error::other("the completed architecture is absent"))?;
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
            original.as_mut()
        else {
            return Err(io::Error::other("the original contract body is absent"));
        };
        if !TokenizerContract::from_gguf(body) {
            return Err(io::Error::other(
                "the original tokenizer contract did not complete",
            ));
        }
        match original.take() {
            Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) => {
                original = Some(body.into_ready())
            }
            reply => {
                original = reply;
                return Err(io::Error::other(
                    "the original construction transition is absent",
                ));
            }
        }
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::ContractReady(ready)) =
            original.as_ref()
        else {
            return Err(io::Error::other(
                "the original tokenizer contract did not become ready",
            ));
        };
        let document = ready.source().document();
        let tokenizer_contract = ready
            .contract()
            .ok_or_else(|| io::Error::other("the original ready contract is absent"))?;

        // ---- step one: the loader maps weights to canonical names -----------------------------------
        let source = GgufWeightSource::of(document).map_err(io::Error::other)?;
        let mut mapping = CanonicalTensorMapping::new();
        for descriptor in document.tensors() {
            let canonical = CanonicalTensorName::new(&descriptor.name).map_err(io::Error::other)?;
            mapping
                .map(canonical, &descriptor.name)
                .map_err(io::Error::other)?;
        }
        println!("canonical_tensor_names={}", mapping.len());

        // ---- step two: the manifest binds target, tokenizer, processors and compatibility -----------
        let target_id = ComponentId::parse("bielik-11b", 1).map_err(io::Error::other)?;
        // The component's artifact hash is the one the source reports, not a second derivation of it:
        // the loader compares them, and two ways of computing "the hash of this file" is exactly the
        // pair-that-must-agree this tree keeps paying for.
        let artifact_hash = source.artifact_hash().clone();
        let target = ModelComponentRef::new(
            target_id.clone(),
            ComponentKind::Target,
            artifact_hash.clone(),
            1,
            WeightArtifactFormat::Gguf,
        );
        let profile_facts = TargetModelProfile::new(
            architecture.embedding_length,
            u32::try_from(architecture.layers.len())
                .map_err(|_| io::Error::other("layer count"))?,
            architecture.vocabulary_size,
            architecture.context_length,
            tenta_model_runtime::QuantizationType::Q4K,
        );
        let position_encoding = vec![LayeredPositionEncoding {
            encoding: PositionEncodingSpec::Rotary(
                RotaryPositionSpec::new(
                    architecture.numerical_parameters.rotary_dimension,
                    f64::from(architecture.numerical_parameters.rope_frequency_base()),
                    RotaryInterleave::Halved,
                    architecture.context_length,
                    PositionScaling::None,
                )
                .map_err(|error| io::Error::other(format!("{error:?}")))?,
            ),
            layers: LayerAssignment::AllLayers,
        }];
        let state_schema = vec![StateSchemaRef {
            schema: semantic("state", "dense-kv")?,
            version: SemanticVersion::new(1),
        }];

        let tokenizer_component = ModelComponentRef::new(
            ComponentId::parse("bielik-11b-tokenizer", 1).map_err(io::Error::other)?,
            ComponentKind::Tokenizer,
            // The tokenizer is inside the same GGUF file, so it is carried by the same artifact.
            artifact_hash.clone(),
            1,
            WeightArtifactFormat::Gguf,
        );
        let tokenizer = TokenizerComponentContract::of(tokenizer_component, tokenizer_contract)
            .map_err(io::Error::other)?;
        let processor = ProcessorComponentContract::new(
            ModelComponentRef::new(
                ComponentId::parse("chat-template", 1).map_err(io::Error::other)?,
                ComponentKind::Processor,
                fixture_hash("processor-artifact", b"chat-template").map_err(io::Error::other)?,
                1,
                WeightArtifactFormat::Gguf,
            ),
            semantic("processor", "chat-template")?,
            fixture_hash("processor-config", &tokenizer_contract.chat_template_sha256)
                .map_err(io::Error::other)?,
        );

        // ---- step three: the component manifest describes version and state schema ------------------
        // One retained Graph construction owns the source, the declared component, the mapping
        // request, the state schema, the builder, its partial helper constructions and the one
        // lender, through every stage, the build and the diagnostics. The manifest below carries
        // its own copies of the component, mapping and schema it signs.
        let signed_target = target.clone();
        let signed_mapping = mapping.clone();
        let signed_state_schema = state_schema.clone();
        let mut construction = ModelGraphConstruction::prepare(
            source,
            target,
            ModelMappingInput::Explicit(mapping),
            state_schema,
            P01Builder { document, profile },
            P01BuildPartial {
                architecture: P01ArchitectureConstruction::new(),
                high: P01HighGraphConstruction::new(),
                lowering: P01LoweringConstruction::new(),
            },
            ModelLoadBudget::new(CONSTRUCTION_LIMITS),
        );
        let mapped = ArtifactStage::of(construction.stage_body())
            .and_then(ArtifactStage::bind)
            .and_then(ManifestStage::registry)
            .and_then(RegistryStage::map);
        let (canonical_shape, physical_encoding) = match &mapped {
            Ok(stage) => {
                let resolved = stage
                    .resolved()
                    .ok_or_else(|| io::Error::other("the resolved mapping is absent"))?;
                (
                    resolved
                        .canonical_shape_digest()
                        .map_err(io::Error::other)?,
                    resolved
                        .physical_encoding_digest()
                        .map_err(io::Error::other)?,
                )
            }
            Err(_) => return Err(io::Error::other(graph_cause(&construction))),
        };
        println!("canonical_shape_digest={canonical_shape}");
        println!("physical_encoding_digest={physical_encoding}");

        let manifest = ModelBundleManifest {
            id: ModelBundleId::new("bielik-11b-bundle")
                .map_err(|error| io::Error::other(format!("{error:?}")))?,
            version: ModelBundleVersion::new(1).map_err(io::Error::other)?,
            schema_version: BundleSchemaVersion::CURRENT,
            target: signed_target,
            target_profile: profile_facts,
            auxiliaries: Vec::new(),
            tokenizer,
            processors: vec![processor],
            sequence_assembly: None,
            output_transforms: ModelOutputTransformPipeline {
                stages: vec![
                    OutputTransformStage {
                        kind: OutputTransformStageKind::LogitScale,
                        transform: semantic("output", "logit-scale")?,
                    },
                    OutputTransformStage {
                        kind: OutputTransformStageKind::Final,
                        transform: semantic("output", "final")?,
                    },
                ],
                ordering_version: Some(OutputTransformOrderingVersion::new(1)),
            },
            compatibility: BundleCompatibilityContract {
                canonical_tensor_mapping: signed_mapping,
                position_encoding,
                state_schema: signed_state_schema,
                weight_bindings: vec![WeightArtifactBinding::new(
                    target_id.clone(),
                    WeightArtifactFormat::Gguf,
                    artifact_hash.clone(),
                    canonical_shape.clone(),
                    physical_encoding.clone(),
                )],
            },
            provenance: ArtifactProvenance::new(
                ProducerIdentity::new(semantic_name("tentaforge-local")?, 1),
                PublisherIdentity::new(semantic_name("tentaforge-local")?, 1),
                BundlePolicyClass::Development,
                fixture_hash("bundle-source", model.as_bytes()).map_err(io::Error::other)?,
                SecureTimestamp::from_seconds(1_000),
            ),
            component_dag: vec![
                ModelBundleComponentEdge::new(
                    target_id.clone(),
                    ComponentId::parse("bielik-11b-tokenizer", 1).map_err(io::Error::other)?,
                    ComponentRelation::DependsOn,
                ),
                ModelBundleComponentEdge::new(
                    target_id.clone(),
                    ComponentId::parse("chat-template", 1).map_err(io::Error::other)?,
                    ComponentRelation::TransformsOutput,
                ),
            ],
        };

        println!(
            "bundle_body_hash={}",
            manifest.canonical_hash().map_err(io::Error::other)?
        );
        println!(
            "bundle_fingerprint={}",
            manifest.fingerprint().map_err(io::Error::other)?
        );
        println!("component_dag_edges={}", manifest.component_dag.len());

        // ---- the signed envelope, and the loader ----------------------------------------------------
        let signer = SignerKeyId::new(semantic_name("local-emitter")?, 1);
        let root = SignerKeyId::new(semantic_name("local-root")?, 1);
        let algorithm = SignatureAlgorithm::new(semantic_name("keyed-digest")?, 1, 256)
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
        let verifier = KeyedDigestVerifier;
        let scope = BundleSignatureScope::of(&manifest).map_err(io::Error::other)?;
        let bytes = KeyedDigestVerifier::sign(&signer, scope.hash());
        let envelope = SignedModelBundleEnvelope::sealed(
            manifest.clone(),
            vec![BundleSignature::new(
                signer.clone(),
                algorithm.clone(),
                ArtifactSignature::new(bytes)
                    .map_err(|error| io::Error::other(format!("{error:?}")))?,
            )],
            vec![SignerCertificateRef::new(
                signer.clone(),
                root.clone(),
                algorithm,
                SecureTimestamp::from_seconds(10_000),
            )],
        )
        .map_err(io::Error::other)?;

        let mut admitted = BTreeSet::new();
        admitted.insert(signer);
        let mut roots = BTreeSet::new();
        roots.insert(root);
        let policy = BundleSignaturePolicy::provisioned(
            1,
            admitted,
            roots,
            128,
            SecureTimestamp::from_seconds(1_000),
        )
        .map_err(io::Error::other)?;
        let loader = BundleLoader::with_policy(
            RoleRegistry::for_schema(BundleSchemaVersion::CURRENT),
            policy,
        );
        let artifacts = artifacts_for(&manifest, tokenizer_contract)?;

        // A development bundle is refused for multi-tenant serving and admitted for one tenant.
        let refused = loader
            .activate(&envelope, &artifacts, &verifier, ServingMode::MultiTenant)
            .err();
        println!("multi_tenant_activation={refused:?}");
        let bundle = loader
            .activate(&envelope, &artifacts, &verifier, ServingMode::SingleTenant)
            .map_err(io::Error::other)?;
        println!("single_tenant_activation=pass");
        println!("activated_fingerprint={}", bundle.fingerprint());

        // ---- steps four and five: the architecture builder and the verifier -------------------------
        if MappedStage::build(&mut construction).is_err() {
            return Err(io::Error::other(graph_cause(&construction)));
        }
        let &(high_nodes, core_nodes) = construction
            .result()
            .ok_or_else(|| io::Error::other("the built graph is absent"))?;
        println!("high_ir_nodes={high_nodes}");
        println!("core_ir_nodes={core_nodes}");
        // The logical charges of both loads against this caller's explicit limits (decision D4).
        let usage = construction.body().charges().usage();
        println!(
            "construction_usage=({},{},{},{}) work_limit={}",
            usage.objects,
            usage.text_bytes,
            usage.work,
            usage.shape_slots,
            CONSTRUCTION_LIMITS.work
        );
        let early = early_budget.usage();
        println!(
            "standalone_from_gguf_usage=({},{},{},{})",
            early.objects, early.text_bytes, early.work, early.shape_slots
        );

        // ---- the format swap -------------------------------------------------------------------------
        let mut swapped = manifest.clone();
        let reexported =
            fixture_hash("safetensors-artifact", &document.sha256()).map_err(io::Error::other)?;
        swapped.target =
            swapped
                .target
                .re_carried(reexported.clone(), 2, WeightArtifactFormat::Safetensors);
        swapped.compatibility.weight_bindings = vec![WeightArtifactBinding::new(
            target_id,
            WeightArtifactFormat::Safetensors,
            reexported,
            canonical_shape,
            physical_encoding,
        )];
        println!(
            "swapped_body_hash={}",
            swapped.canonical_hash().map_err(io::Error::other)?
        );
        println!(
            "swapped_fingerprint={}",
            swapped.fingerprint().map_err(io::Error::other)?
        );
        println!(
            "fingerprint_survives_swap={}",
            swapped.fingerprint().map_err(io::Error::other)?
                == manifest.fingerprint().map_err(io::Error::other)?
        );
        println!(
            "body_hash_moves_with_swap={}",
            swapped.canonical_hash().map_err(io::Error::other)?
                != manifest.canonical_hash().map_err(io::Error::other)?
        );
        println!("extension_flow=pass");
        Ok(())
    })();
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(cause) => {
            if let Some(raw) = read_pending
                .as_ref()
                .and_then(|body| body.refusal())
                .or_else(|| read_reply.as_ref().and_then(|reply| reply.refusal()))
            {
                eprintln!("{raw}");
            } else if let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
                &original
            {
                if let Some(raw) = body.refusal() {
                    eprintln!("{raw}");
                } else {
                    eprintln!("{cause}");
                }
            } else {
                eprintln!("{cause}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}

fn artifacts_for(
    manifest: &ModelBundleManifest,
    tokenizer_contract: &TokenizerContract,
) -> io::Result<ComponentArtifactSet> {
    fn offer(set: &mut ComponentArtifactSet, component: &ModelComponentRef) -> io::Result<()> {
        set.offer(ResolvedComponentArtifact::new(
            component.id().clone(),
            component.artifact_hash().clone(),
            component.artifact_version(),
            component.format().clone(),
        ))
        .map_err(io::Error::other)
    }
    let mut set = ComponentArtifactSet::new();
    offer(&mut set, &manifest.target)?;
    let tokenizer = manifest.tokenizer.component();
    set.offer(ResolvedComponentArtifact::for_tokenizer(
        tokenizer.id().clone(),
        tokenizer.artifact_hash().clone(),
        tokenizer.artifact_version(),
        tokenizer.format().clone(),
        tokenizer_contract.clone(),
    ))
    .map_err(io::Error::other)?;
    for processor in &manifest.processors {
        offer(&mut set, processor.component())?;
    }
    Ok(set)
}

fn semantic_name(text: &str) -> io::Result<SemanticName> {
    SemanticName::new(text).map_err(|error| io::Error::other(format!("{error:?}")))
}

fn semantic(namespace: &str, text: &str) -> io::Result<RegisteredSemanticId> {
    Ok(RegisteredSemanticId::new(
        SemanticNamespace::new(namespace)
            .map_err(|error| io::Error::other(format!("{error:?}")))?,
        semantic_name(text)?,
        SemanticVersion::new(1),
        fixture_hash("semantic-schema", text.as_bytes()).map_err(io::Error::other)?,
    ))
}

fn argument(name: &str) -> io::Result<String> {
    let mut input = env::args().skip(1);
    while let Some(flag) = input.next() {
        if flag == name {
            return input
                .next()
                .ok_or_else(|| io::Error::other(format!("missing value for {name}")));
        }
    }
    Err(io::Error::other(format!("missing {name}")))
}
