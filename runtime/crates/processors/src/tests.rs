// =============================================================================
// File: tests.rs
// Description: What the card asks to be proved: that both orders are data, that a recorded order
//              is the executed one, that a mask precedes every draw, and that a seed reproduces a
//              whole sequence.
// Example: cargo test -p tenta-processors
// =============================================================================

//! Every test here is written to fail if the property stops holding, not to observe that a call
//! returned `Ok`. The three that carry the card are:
//!
//! - [`pipeline_order_is_data_not_code`] swaps two stages of the model's output pipeline and
//!   checks *both* consequences chapter 9.1 names: the logits differ, and the model fingerprint
//!   differs. The fingerprint comes from `tenta-plan`, which is where it is defined, so the test
//!   cannot pass by this crate agreeing with itself.
//! - [`sampling_order_round_trips_through_request_state`] records two different orders, reads them
//!   back through the request-state checkpoint and re-runs them, for two orders that give
//!   different answers.
//! - [`constraint_mask_precedes_the_draw`] draws thousands of times and checks that no token the
//!   constraint denied was ever produced.

use crate::branching::{BestOfPolicy, BranchId, BranchSet, MAX_BRANCHES, PrefixState};
use crate::coverage::{AssertedBundleCoverage, SignedComponentRole};
use crate::error::{ProcessorRefusal, ProcessorResult};
use crate::logits::Logits;
use crate::logprobs::{CaptureIdentity, LogprobCapture};
use crate::processor::{ProcessorContract, ProcessorKind, ProcessorSet, ProcessorVersion};
use crate::rng::LogicalRng;
use crate::sampling::{
    SAMPLING_ORDER_SCHEMA_VERSION, SamplingContext, SamplingPhase, SamplingPipeline,
    SamplingPipelineBuilder, SamplingStage, SelectionMethod,
};
use crate::sandbox::{BYTES_COPIED_A_STEP, BYTES_READ_A_STEP, Sandbox, SandboxBudget};
use crate::termination::{TerminationCause, TerminationPolicy, TerminationVerdict};
use crate::transforms::{
    OutputTransformProgram, OutputTransformRegistry, OutputTransformSemantics,
};
use std::collections::BTreeSet;
use std::time::Duration;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_ir::{
    ModelOutputTransformPipeline, OutputTransformOrderingVersion, OutputTransformStage,
    OutputTransformStageKind,
};
use tenta_quant::{RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion};
use tenta_request_runtime::{CheckpointKind, StopReason, TokenId, TokenPiece};
use tenta_structured_output::{
    ByteVocabulary, ConstraintSpec, GenerationState, GrammarLimits, TokenConstraint, TokenMask,
    TokenVocabulary, VocabularySize,
};

// ---- fixtures -----------------------------------------------------------------------------------

fn hash(label: &str) -> ContentHash {
    // A deterministic fixture digest. The domain is a real schema identity so nothing in the tree
    // can compare it against a hash from another domain by accident.
    let domain = SchemaId::new("processors-test-fixture", 1).expect("canonical schema name");
    let mut digest = [0_u8; 32];
    for (slot, byte) in digest.iter_mut().zip(label.bytes().cycle().take(32)) {
        *slot = byte;
    }
    ContentHash::new(domain, digest)
}

fn semantic(name: &str) -> RegisteredSemanticId {
    RegisteredSemanticId::new(
        SemanticNamespace::new("tentaforge").expect("canonical namespace"),
        SemanticName::new(name).expect("canonical name"),
        SemanticVersion::new(1),
        hash("semantic-schema"),
    )
}

fn stage(kind: OutputTransformStageKind, name: &str) -> OutputTransformStage {
    OutputTransformStage {
        kind,
        transform: semantic(name),
    }
}

fn size(tokens: u32) -> VocabularySize {
    VocabularySize::new(tokens, &GrammarLimits::strict()).expect("a legal vocabulary size")
}

fn logits_of(values: &[f32]) -> Logits {
    Logits::new(size(values.len() as u32), values.to_vec()).expect("finite logits")
}

// ---- the output transform pipeline: order is data ------------------------------------------------

/// Builds the two registries and the two pipelines that differ only by the order of two stages of
/// one kind.
///
/// Two *processor* stages, because ordering version 1 requires the stage kinds to be
/// non-decreasing: `logit scale` and `softcap` cannot legally be swapped, and a test that swapped
/// them would be testing the order check rather than the order. Bias and gain are both processors,
/// both orders compile, and they do not commute.
fn two_orders() -> (
    OutputTransformRegistry,
    ModelOutputTransformPipeline,
    ModelOutputTransformPipeline,
) {
    let bias_stage = stage(OutputTransformStageKind::Processor, "bias");
    let gain_stage = stage(OutputTransformStageKind::Processor, "gain");
    let mut registry = OutputTransformRegistry::new();
    registry
        .register(
            bias_stage.clone(),
            OutputTransformSemantics::bias(vec![(TokenId::new(0), 1.0)]).expect("a finite bias"),
        )
        .expect("a first registration");
    registry
        .register(
            gain_stage.clone(),
            OutputTransformSemantics::gain(vec![(TokenId::new(0), 2.0)]).expect("a positive gain"),
        )
        .expect("a second registration");
    let version = Some(OutputTransformOrderingVersion::new(1));
    (
        registry,
        ModelOutputTransformPipeline {
            stages: vec![bias_stage.clone(), gain_stage.clone()],
            ordering_version: version,
        },
        ModelOutputTransformPipeline {
            stages: vec![gain_stage, bias_stage],
            ordering_version: version,
        },
    )
}

#[test]
fn pipeline_order_is_data_not_code() {
    let (registry, bias_then_gain, gain_then_bias) = two_orders();

    // 1. The same input gives different logits.
    let mut first = logits_of(&[1.0, 0.0, 0.0]);
    OutputTransformProgram::compile(&bias_then_gain, &registry)
        .expect("a legal pipeline")
        .apply(&mut first)
        .expect("the stages run");
    let mut second = logits_of(&[1.0, 0.0, 0.0]);
    OutputTransformProgram::compile(&gain_then_bias, &registry)
        .expect("a legal pipeline")
        .apply(&mut second)
        .expect("the stages run");
    assert_eq!(
        first.get(TokenId::new(0)).expect("token zero"),
        4.0,
        "bias then gain is (1 + 1) * 2"
    );
    assert_eq!(
        second.get(TokenId::new(0)).expect("token zero"),
        3.0,
        "gain then bias is 1 * 2 + 1"
    );
    assert_ne!(first, second, "two orders produced one answer");

    // 2. And the model fingerprint moves with the order. The fingerprint is `tenta-plan`'s, so this
    //    half of the criterion is not this crate agreeing with itself.
    let left = fingerprint::of(&bias_then_gain);
    let right = fingerprint::of(&gain_then_bias);
    assert_ne!(
        left, right,
        "two output transform orders produced one model fingerprint"
    );
    // The same order twice is the same fingerprint, so the inequality above is about the order and
    // not about the fingerprint being unstable.
    assert_eq!(left, fingerprint::of(&bias_then_gain));
}

/// The model fingerprint of one output transform pipeline, built through `tenta-plan`.
mod fingerprint {
    use super::hash;
    use std::collections::BTreeSet;
    use tenta_core_types::ContentHash;
    use tenta_device::state::{
        AlignmentRequirement, StateAccessOperation, StateEncodingPhase,
        StateEncodingProfilePattern, StateKernelAccessProfile, StateLayoutClass,
    };
    use tenta_ir::{
        AttentionMemorySpec, AttentionWindow, DenseKvSpec, ErrorContractRef, LayerAssignment,
        LayeredPositionEncoding, ModelOutputTransformPipeline, NumericalLineageRoot,
        PositionEncodingSpec, PositionScaling, RotaryInterleave, RotaryPositionSpec,
    };
    use tenta_plan::{
        ModelBundleId, NumericalLineage, OwnedByLineage, StateEncodingProfileRef,
        StateTranscodeGraphVersion, StatefulVariantFingerprint, StatefulVariantFingerprintDraft,
    };

    /// The fingerprint of a variant that differs from its neighbour only in `output_spec`.
    pub fn of(pipeline: &ModelOutputTransformPipeline) -> ContentHash {
        let profile = StateEncodingProfilePattern::new("kv-at-rest", 1).expect("canonical pattern");
        let schema = StateEncodingProfilePattern::new("kv-schema", 1).expect("canonical pattern");
        let draft = StatefulVariantFingerprintDraft {
            model_bundle_id: ModelBundleId::new("fixture-bundle").expect("canonical id"),
            model_bundle_version: 1,
            model_bundle_hash: hash("bundle"),
            state_schema: hash("state-schema"),
            encoding_policy: hash("encoding-policy"),
            encoding_profile_refs: BTreeSet::from([StateEncodingProfileRef::new(
                profile,
                hash("profile-body"),
                schema,
                hash("schema-body"),
            )]),
            resolved_encoding_map_root: hash("encoding-map-root"),
            numerical_lineage_root: OwnedByLineage,
            error_contract: OwnedByLineage,
            state_transcode_graph_version: StateTranscodeGraphVersion::new(1),
            kernel_access_profiles: vec![StateKernelAccessProfile {
                operation: StateAccessOperation::Append,
                encoding: StateEncodingProfilePattern::new("kv-in-use", 1)
                    .expect("canonical pattern"),
                phase: StateEncodingPhase::InUse,
                layout: StateLayoutClass::Paged,
                alignment: AlignmentRequirement(256),
                mutable_access: true,
            }],
            position_spec: vec![LayeredPositionEncoding {
                encoding: PositionEncodingSpec::Rotary(
                    RotaryPositionSpec::new(
                        128,
                        10_000.0,
                        RotaryInterleave::Halved,
                        4_096,
                        PositionScaling::None,
                    )
                    .expect("a legal rotary specification"),
                ),
                layers: LayerAssignment::AllLayers,
            }],
            attention_spec: vec![AttentionMemorySpec::DenseKv(DenseKvSpec {
                query_heads: 32,
                kv_heads: 8,
                head_dim: 128,
                window: AttentionWindow::Full,
            })],
            routing_spec: None,
            sequence_spec: None,
            output_spec: pipeline.clone(),
        };
        let lineage = NumericalLineage::exact(
            NumericalLineageRoot::new(hash("lineage-root")),
            ErrorContractRef::new(hash("error-contract")),
        );
        StatefulVariantFingerprint::new(draft, &lineage)
            .identity()
            .expect("a fingerprint identity")
    }
}

#[test]
fn unknown_transform_stage_is_error() {
    let (registry, pipeline, _) = two_orders();
    // A stage naming semantics nobody registered. The stage kind is legal and its position is
    // legal, so the only thing wrong with it is that the registry cannot resolve it.
    let unknown = ModelOutputTransformPipeline {
        stages: vec![stage(
            OutputTransformStageKind::Softcap,
            "nobody-registered",
        )],
        ordering_version: Some(OutputTransformOrderingVersion::new(1)),
    };
    let refusal =
        OutputTransformProgram::compile(&unknown, &registry).expect_err("nothing resolves it");
    assert!(
        matches!(refusal, ProcessorRefusal::UnknownOutputTransform { .. }),
        "an unresolved stage was answered with {refusal} rather than a refusal"
    );

    // And it is a refusal rather than a skip: the resolvable pipeline of the same length compiles
    // and runs, so the difference between the two is the unknown stage and not the pipeline shape.
    let program = OutputTransformProgram::compile(&pipeline, &registry).expect("it resolves");
    assert_eq!(program.len(), 2);

    // A pipeline without an ordering version, and one with a version this build does not know.
    let unversioned = ModelOutputTransformPipeline {
        stages: pipeline.stages.clone(),
        ordering_version: None,
    };
    assert_eq!(
        OutputTransformProgram::compile(&unversioned, &registry),
        Err(ProcessorRefusal::OutputPipelineWithoutOrderingVersion)
    );
    let future = ModelOutputTransformPipeline {
        stages: pipeline.stages.clone(),
        ordering_version: Some(OutputTransformOrderingVersion::new(9_999)),
    };
    assert!(matches!(
        OutputTransformProgram::compile(&future, &registry),
        Err(ProcessorRefusal::UnknownOutputOrderingVersion { .. })
    ));
    // An empty pipeline claims an order over nothing.
    let empty = ModelOutputTransformPipeline {
        stages: Vec::new(),
        ordering_version: Some(OutputTransformOrderingVersion::new(1)),
    };
    assert_eq!(
        OutputTransformProgram::compile(&empty, &registry),
        Err(ProcessorRefusal::EmptyOutputPipeline)
    );
}

#[test]
fn an_output_stage_out_of_the_declared_order_is_refused() {
    let scale = stage(OutputTransformStageKind::LogitScale, "scale");
    let softcap = stage(OutputTransformStageKind::Softcap, "softcap");
    let mut registry = OutputTransformRegistry::new();
    registry
        .register(
            scale.clone(),
            OutputTransformSemantics::scale(2.0).expect("a positive factor"),
        )
        .expect("registered");
    registry
        .register(
            softcap.clone(),
            OutputTransformSemantics::softcap(1.0).expect("a positive cap"),
        )
        .expect("registered");
    let version = Some(OutputTransformOrderingVersion::new(1));
    // The canonical order is `tenta-ir`'s table; this reads it rather than restating it.
    let order = OutputTransformOrderingVersion::new(1)
        .canonical_order()
        .expect("this build knows version one");
    assert!(
        order
            .iter()
            .position(|kind| *kind == OutputTransformStageKind::LogitScale)
            < order
                .iter()
                .position(|kind| *kind == OutputTransformStageKind::Softcap),
        "the fixture assumes scale ranks before softcap in the declared table"
    );
    let legal = ModelOutputTransformPipeline {
        stages: vec![scale.clone(), softcap.clone()],
        ordering_version: version,
    };
    OutputTransformProgram::compile(&legal, &registry).expect("the declared order compiles");
    let illegal = ModelOutputTransformPipeline {
        stages: vec![softcap, scale],
        ordering_version: version,
    };
    let refusal =
        OutputTransformProgram::compile(&illegal, &registry).expect_err("the reversed order");
    assert!(
        matches!(refusal, ProcessorRefusal::OutputStageOutOfOrder { .. }),
        "the reversed order was answered with {refusal}"
    );
}

// ---- the sampling pipeline: order is data, and the type enforces it ------------------------------

fn selection(method: SelectionMethod) -> SamplingStage {
    SamplingStage::selection(method).expect("a legal selection")
}

#[test]
fn an_out_of_order_sampling_pipeline_is_refused() {
    // Temperature before the constraints is not configuration; it is a different contract.
    let refusal = SamplingPipelineBuilder::current()
        .expect("this build knows its own ordering")
        .then(SamplingStage::temperature(0.8).expect("a legal temperature"))
        .then(SamplingStage::Constraint)
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect_err("temperature ranks after constraints");
    assert!(
        matches!(refusal, ProcessorRefusal::SamplingStageOutOfOrder { .. }),
        "an out-of-order pipeline was answered with {refusal}"
    );

    // A pipeline with no selection, with two, and with the selection not last.
    assert_eq!(
        SamplingPipelineBuilder::current()
            .expect("current")
            .then(SamplingStage::temperature(1.0).expect("legal"))
            .finish(),
        Err(ProcessorRefusal::SelectionStageMiscount { found: 0 })
    );
    let two = SamplingPipelineBuilder::current()
        .expect("current")
        .then(selection(SelectionMethod::Greedy))
        .then(selection(SelectionMethod::Seeded))
        .finish()
        .expect_err("two selections");
    assert!(matches!(
        two,
        ProcessorRefusal::DuplicateSamplingStage { .. }
            | ProcessorRefusal::SelectionStageMiscount { .. }
    ));
    let not_last = SamplingPipelineBuilder::current()
        .expect("current")
        .then(selection(SelectionMethod::Greedy))
        .then(SamplingStage::top_k(2).expect("legal"))
        .finish()
        .expect_err("selection is not last");
    assert!(matches!(
        not_last,
        ProcessorRefusal::SamplingStageOutOfOrder { .. }
            | ProcessorRefusal::SelectionNotLast { .. }
    ));

    // A duplicate stage kind contradicts itself.
    assert_eq!(
        SamplingPipelineBuilder::current()
            .expect("current")
            .then(SamplingStage::top_k(2).expect("legal"))
            .then(SamplingStage::top_k(3).expect("legal"))
            .then(selection(SelectionMethod::Greedy))
            .finish(),
        Err(ProcessorRefusal::DuplicateSamplingStage { stage: "top-k" })
    );

    // An ordering version this build does not know.
    assert_eq!(
        SamplingPipelineBuilder::for_version(4_242).map(|_| ()),
        Err(ProcessorRefusal::UnknownSamplingOrderVersion { version: 4_242 })
    );
}

#[test]
fn two_legal_sampling_orders_give_different_answers() {
    // Both orders are inside the truncation phase, so both are legal — and they are not the same
    // computation. Truncation renormalizes over what survives, so running top-k first changes the
    // distribution top-p then measures: with one dominant token, `top-k(4)` lifts the leader above
    // the 0.95 nucleus on its own and top-p keeps one candidate, while top-p over the untruncated
    // distribution needs two to reach the same mass. This is why the order has to be recorded
    // rather than assumed.
    let values = [5.0_f32, 1.0, 0.9, 0.8, 0.7];
    let k_then_p = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::top_k(4).expect("legal"))
        .then(SamplingStage::top_p(0.95).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("a legal pipeline");
    let p_then_k = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::top_p(0.95).expect("legal"))
        .then(SamplingStage::top_k(4).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("a legal pipeline");
    let left = run(&k_then_p, &values, 11);
    let right = run(&p_then_k, &values, 11);
    assert_eq!(left.candidate_count(), 1);
    assert_eq!(right.candidate_count(), 2);
    assert_ne!(
        left.candidate_count(),
        right.candidate_count(),
        "top-k then top-p and top-p then top-k kept the same candidates"
    );
    assert_ne!(
        left.candidate_digest(),
        right.candidate_digest(),
        "two orders produced one candidate set"
    );
}

fn run(pipeline: &SamplingPipeline, values: &[f32], seed: u64) -> crate::sampling::SamplingDraw {
    let mut logits = logits_of(values);
    let mut rng = LogicalRng::root(seed);
    let state = GenerationState::start(size(values.len() as u32));
    let mut context = SamplingContext::new(&[], &mut rng, None, &state);
    pipeline
        .sample(&mut logits, &mut context)
        .expect("the pipeline selects")
}

/// **The model's soft-cap is the first stage** (ABI 71): it reads the row before a temperature does, the stage after
/// a temperature is refused, it rounds the same bits as `tenta_soft_cap`, it keeps a suppressed token suppressed and it
/// reads back from a recorded body.
///
/// **Mutation.** Apply the cap after the temperature, or skip the stage: the capped row's draws or the bits differ.
#[test]
fn the_soft_cap_is_the_first_stage_and_reads_back() {
    let values = [80.0_f32, 75.0, 31.0, -2.5, f32::NEG_INFINITY];
    let capped = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::soft_cap(30.0).expect("legal"))
        .then(SamplingStage::temperature(0.8).expect("legal"))
        .then(selection(SelectionMethod::Seeded))
        .finish()
        .expect("a legal pipeline");
    assert!(
        SamplingPipelineBuilder::current()
            .expect("current")
            .then(SamplingStage::temperature(0.8).expect("legal"))
            .then(SamplingStage::soft_cap(30.0).expect("legal"))
            .then(selection(SelectionMethod::Seeded))
            .finish()
            .is_err(),
        "a soft-cap after the temperature was admitted"
    );
    for refused in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
        assert!(SamplingStage::soft_cap(refused).is_err(), "{refused}");
    }
    // the stage's row is `tenta_soft_cap`'s, and a suppressed token stays suppressed
    let mut row = logits_of(&values);
    row.soft_cap(30.0);
    for (value, read) in values.iter().zip(row.values()) {
        assert_eq!(
            read.to_bits(),
            tenta_numerics::tenta_soft_cap(*value, 30.0).to_bits()
        );
    }
    assert_eq!(row.values()[4], f32::NEG_INFINITY);
    // the capped draw is the uncapped pipeline's draw of the capped row; the two large logits come close together
    let plain = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::temperature(0.8).expect("legal"))
        .then(selection(SelectionMethod::Seeded))
        .finish()
        .expect("a legal pipeline");
    let mut second = 0;
    for seed in 0..256_u64 {
        let draw = run(&capped, &values, seed);
        assert_eq!(draw.token(), run(&plain, row.values(), seed).token());
        if draw.token().get() == 1 {
            second += 1;
        }
        assert_eq!(run(&plain, &values, seed).token().get(), 0);
    }
    assert!(second > 20, "the cap left token 1 {second} draws of 256");
    let resumed =
        SamplingPipeline::from_checkpoint_body(&capped.checkpoint_body().expect("a body"))
            .expect("it reads back");
    assert_eq!(resumed.stages(), capped.stages());
}

#[test]
fn sampling_order_round_trips_through_request_state() {
    let values = [5.0_f32, 1.0, 0.9, 0.8, 0.7];
    let orders = [
        SamplingPipelineBuilder::current()
            .expect("current")
            .then(SamplingStage::top_k(4).expect("legal"))
            .then(SamplingStage::top_p(0.95).expect("legal"))
            .then(selection(SelectionMethod::Seeded))
            .finish()
            .expect("a legal pipeline"),
        SamplingPipelineBuilder::current()
            .expect("current")
            .then(SamplingStage::top_p(0.95).expect("legal"))
            .then(SamplingStage::top_k(4).expect("legal"))
            .then(selection(SelectionMethod::Seeded))
            .finish()
            .expect("a legal pipeline"),
    ];
    let mut digests = BTreeSet::new();
    for pipeline in &orders {
        // What the decode commit stores.
        let body = pipeline.checkpoint_body().expect("a body");
        let checkpoint = pipeline.checkpoint().expect("a checkpoint");
        assert_eq!(
            checkpoint.kind(),
            CheckpointKind::Sampler,
            "the sampler body landed in another slot"
        );
        digests.insert(checkpoint.content().clone());

        // What a resumed request reads back.
        let resumed = SamplingPipeline::from_checkpoint_body(&body).expect("it reads back");
        assert_eq!(
            resumed.stages(),
            pipeline.stages(),
            "the recorded order is not the order that was read back"
        );
        assert_eq!(resumed.version(), pipeline.version());

        // And the resumed pipeline runs the same computation, for every seed.
        for seed in 0..32_u64 {
            let before = run(pipeline, &values, seed);
            let after = run(&resumed, &values, seed);
            assert_eq!(
                before, after,
                "a resumed request computed something else at seed {seed}"
            );
        }
    }
    assert_eq!(
        digests.len(),
        2,
        "two different recorded orders produced one checkpoint digest"
    );

    // The two orders are genuinely different, so the round trip is not trivially satisfied by both
    // being the same list.
    assert_ne!(orders[0].stages(), orders[1].stages());
    assert_ne!(
        run(&orders[0], &values, 5).candidate_digest(),
        run(&orders[1], &values, 5).candidate_digest()
    );
}

#[test]
fn a_recorded_order_that_is_not_readable_is_refused() {
    let pipeline = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::top_k(2).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("a legal pipeline");
    let body = pipeline.checkpoint_body().expect("a body");

    // Truncated.
    for cut in 1..body.len() {
        let refusal = SamplingPipeline::from_checkpoint_body(&body[..cut]);
        assert!(
            refusal.is_err(),
            "a body cut at {cut} of {} was read as a pipeline",
            body.len()
        );
    }
    // Trailing bytes.
    let mut extended = body.clone();
    extended.push(0);
    assert!(matches!(
        SamplingPipeline::from_checkpoint_body(&extended),
        Err(ProcessorRefusal::MalformedSamplerCheckpoint { .. })
    ));
    // A schema version this build does not have: flip the first `u32` payload byte.
    let mut wrong = body.clone();
    if let Some(slot) = wrong.get_mut(4) {
        *slot = 9;
    }
    assert!(SamplingPipeline::from_checkpoint_body(&wrong).is_err());
}

// ---- determinism --------------------------------------------------------------------------------

#[test]
fn a_seed_reproduces_a_whole_sequence_and_a_different_seed_does_not() {
    let pipeline = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::temperature(1.0).expect("legal"))
        .then(selection(SelectionMethod::Seeded))
        .finish()
        .expect("a legal pipeline");
    let sequence = |seed: u64| -> Vec<u32> {
        let mut rng = LogicalRng::root(seed);
        let mut produced = Vec::new();
        for step in 0..64_u32 {
            // The logits move every step, so a sequence that matched only because the distribution
            // never changed would not match here.
            let values: Vec<f32> = (0..8_u32)
                .map(|token| ((token * 7 + step * 3) % 11) as f32 * 0.3)
                .collect();
            let mut logits = logits_of(&values);
            let state = GenerationState::start(size(8));
            let mut context = SamplingContext::new(&[], &mut rng, None, &state);
            let draw = pipeline
                .sample(&mut logits, &mut context)
                .expect("the pipeline selects");
            produced.push(draw.token().get());
        }
        produced
    };
    let first = sequence(0xfeed_beef);
    let again = sequence(0xfeed_beef);
    assert_eq!(
        first, again,
        "the same seed over the same logits produced two sequences"
    );
    assert_eq!(first.len(), 64);
    assert!(
        first.iter().collect::<BTreeSet<_>>().len() > 1,
        "the sequence is constant, so equality proves nothing"
    );
    let other = sequence(0xfeed_bef0);
    assert_ne!(
        first, other,
        "two seeds produced one sequence over sixty-four draws"
    );
}

#[test]
fn the_generator_is_a_function_of_seed_stream_and_counter() {
    // Round trip through the checkpoint body, at a non-zero counter.
    let mut rng = LogicalRng::root(9);
    let mut before = Vec::new();
    for _ in 0..17 {
        before.push(rng.next_u64().expect("a draw"));
    }
    let body = rng.checkpoint_body();
    let restored = LogicalRng::from_checkpoint_body(&body).expect("it reads back");
    assert_eq!(restored, rng);
    assert_eq!(restored.counter(), 17);

    // A preempted generator continues where it stopped.
    let mut continued = restored;
    let mut resumed = rng;
    for _ in 0..17 {
        assert_eq!(
            continued.next_u64().expect("a draw"),
            resumed.next_u64().expect("a draw")
        );
    }

    // And seeking is meaningful, because the generator has no history.
    let mut sought = LogicalRng::root(9);
    sought.seek(17);
    assert_eq!(sought.next_u64().expect("a draw"), before_at(9, 17));

    // The checkpoint always lands in the generator slot.
    assert_eq!(
        rng.checkpoint().expect("a checkpoint").kind(),
        CheckpointKind::Rng
    );

    // A malformed body is a refusal, never a generator with a guessed field.
    for cut in 0..body.len() {
        assert!(
            LogicalRng::from_checkpoint_body(&body[..cut]).is_err(),
            "a body cut at {cut} was read as a generator"
        );
    }
    let mut extended = body.clone();
    extended.push(0);
    assert!(matches!(
        LogicalRng::from_checkpoint_body(&extended),
        Err(ProcessorRefusal::MalformedRngCheckpoint { .. })
    ));
}

fn before_at(seed: u64, counter: u64) -> u64 {
    let mut rng = LogicalRng::root(seed);
    for _ in 0..counter {
        rng.next_u64().expect("a draw");
    }
    rng.next_u64().expect("a draw")
}

#[test]
fn the_generator_refuses_at_its_last_draw() {
    let mut rng = LogicalRng::root(1);
    rng.seek(u64::MAX);
    assert!(matches!(
        rng.next_u64(),
        Err(ProcessorRefusal::RngCounterExhausted { .. })
    ));
}

#[test]
fn a_unit_draw_is_inside_the_half_open_interval() {
    let mut rng = LogicalRng::root(0x1234_5678_9abc_def0);
    for _ in 0..100_000 {
        let value = rng.next_unit().expect("a draw");
        assert!(
            (0.0..1.0).contains(&value),
            "a unit draw left the interval: {value}"
        );
    }
}

// ---- constraints: the mask precedes the draw -----------------------------------------------------

/// A vocabulary whose pieces spell a small JSON alphabet.
fn constrained_vocabulary() -> ByteVocabulary {
    ByteVocabulary::spelled(
        &["[", "]", ",", "0", "1", "2", "<eos>"],
        6,
        &GrammarLimits::strict(),
    )
    .expect("a legal vocabulary")
}

#[test]
fn constraint_mask_precedes_the_draw() {
    let limits = GrammarLimits::strict();
    let vocabulary = constrained_vocabulary();
    let tokens = vocabulary.size(&limits).expect("a size");
    let pipeline = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::Constraint)
        .then(SamplingStage::temperature(1.5).expect("legal"))
        .then(SamplingStage::top_k(4).expect("legal"))
        .then(selection(SelectionMethod::Seeded))
        .finish()
        .expect("a legal pipeline");

    let mut denied_seen = 0_u64;
    let mut draws = 0_u64;
    for seed in 0..2_048_u64 {
        let mut constraint = ConstraintSpec::JsonMode
            .compile(Box::new(vocabulary.clone()), limits)
            .expect("json mode compiles");
        let mut rng = LogicalRng::root(seed);
        let mut state = GenerationState::start(tokens);
        for step in 0..16 {
            // The mask the constraint would hand out, taken independently of the pipeline.
            let expected = match constraint.allowed_tokens(&state) {
                Ok(mask) => mask,
                Err(_) => break,
            };
            let denied: Vec<TokenId> = tokens
                .tokens()
                .filter(|token| !expected.is_allowed(*token).unwrap_or(false))
                .collect();
            denied_seen += denied.len() as u64;

            // Every non-suppressed token carries a large logit, so an unconstrained sampler would
            // pick a denied token most of the time. The only thing stopping it is the mask.
            let values: Vec<f32> = (0..tokens.get())
                .map(|token| ((token + step) % 5) as f32)
                .collect();
            let mut logits = logits_of(&values);
            let history: Vec<TokenId> = state.committed().to_vec();
            let drawn = {
                let mut context =
                    SamplingContext::new(&history, &mut rng, Some(&mut constraint), &state);
                pipeline.sample(&mut logits, &mut context)
            };
            let Ok(draw) = drawn else { break };
            draws += 1;
            assert!(
                !denied.contains(&draw.token()),
                "seed {seed} step {step} produced token {} which the mask denied",
                draw.token()
            );
            assert!(
                expected.is_allowed(draw.token()).expect("inside"),
                "the drawn token is outside the mask taken before the draw"
            );
            if constraint.update(draw.token()).is_err() {
                break;
            }
            if state.commit(draw.token(), &limits).is_err() {
                break;
            }
            if draw.token() == vocabulary.end_of_sequence() {
                break;
            }
        }
    }
    assert!(
        draws > 2_000,
        "the fixture took {draws} draws, which is not `over many draws`"
    );
    assert!(
        denied_seen > 0,
        "no token was ever denied, so the test proves nothing"
    );
}

#[test]
fn a_constraint_cannot_be_carried_without_a_stage_that_applies_it() {
    let limits = GrammarLimits::strict();
    let vocabulary = constrained_vocabulary();
    let tokens = vocabulary.size(&limits).expect("a size");
    let mut constraint = ConstraintSpec::JsonMode
        .compile(Box::new(vocabulary), limits)
        .expect("json mode compiles");
    let no_stage = SamplingPipelineBuilder::current()
        .expect("current")
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("a legal pipeline");
    let mut logits = logits_of(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let mut rng = LogicalRng::root(1);
    let state = GenerationState::start(tokens);
    let mut context = SamplingContext::new(&[], &mut rng, Some(&mut constraint), &state);
    assert_eq!(
        no_stage.sample(&mut logits, &mut context),
        Err(ProcessorRefusal::ConstraintWithoutStage),
        "a constraint was carried through a pipeline that never applies it"
    );

    // And the mirror: a constraint stage with nothing to apply.
    let with_stage = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::Constraint)
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("a legal pipeline");
    let mut rng = LogicalRng::root(1);
    let mut context = SamplingContext::new(&[], &mut rng, None, &state);
    assert_eq!(
        with_stage.sample(&mut logits, &mut context),
        Err(ProcessorRefusal::ConstraintStageWithoutConstraint)
    );
}

// ---- the sampling methods -----------------------------------------------------------------------

#[test]
fn every_sampling_method_is_a_pipeline_entry_with_its_own_behaviour() {
    let values = [0.0_f32, 1.0, 2.0, 3.0, 4.0];

    // Greedy takes the largest logit and consumes no randomness.
    let greedy = SamplingPipelineBuilder::current()
        .expect("current")
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    let draw = run(&greedy, &values, 3);
    assert_eq!(draw.token(), TokenId::new(4));
    assert_eq!(
        draw.rng_span().0,
        draw.rng_span().1,
        "greedy drew randomness"
    );

    // Temperature zero is greedy, and it collapses the candidate set to one.
    let cold = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::temperature(0.0).expect("legal"))
        .then(selection(SelectionMethod::Seeded))
        .finish()
        .expect("legal");
    let draw = run(&cold, &values, 3);
    assert_eq!(draw.token(), TokenId::new(4));
    assert_eq!(draw.candidate_count(), 1);

    // Top-k keeps exactly k.
    let top_k = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::top_k(2).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    assert_eq!(run(&top_k, &values, 3).candidate_count(), 2);

    // Top-p keeps the smallest prefix reaching the mass, and a smaller mass keeps fewer.
    let wide = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::top_p(0.99).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    let narrow = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::top_p(0.3).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    assert!(
        run(&narrow, &values, 3).candidate_count() < run(&wide, &values, 3).candidate_count(),
        "a narrower nucleus kept as many candidates as a wider one"
    );

    // Min-p drops everything far below the best.
    let min_p = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::min_p(0.5).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    let kept = run(&min_p, &values, 3).candidate_count();
    assert!((1..5).contains(&kept), "min-p kept {kept} of five");

    // Typical keeps candidates near the entropy, which for a skewed distribution is not the top.
    let typical = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::typical(0.5).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    let typical_draw = run(&typical, &values, 3);
    assert!(typical_draw.candidate_count() >= 1);

    // Beam search is declared and refused; `beam_search_is_refused_rather_than_answered_as_greedy`
    // is the whole of its behaviour and it is deliberately not a pipeline entry.

    // Best-of draws, and declares the width the request forks.
    let best_of = SamplingPipelineBuilder::current()
        .expect("current")
        .then(selection(SelectionMethod::BestOf { candidates: 4 }))
        .finish()
        .expect("legal");
    let draw = run(&best_of, &values, 3);
    assert_eq!(
        draw.rng_span().1,
        draw.rng_span().0 + 1,
        "best-of did not draw"
    );
    assert_eq!(SelectionMethod::BestOf { candidates: 4 }.width(), 4);
}

#[test]
fn the_penalties_are_three_different_functions_of_the_history() {
    let values = [1.0_f32, 1.0, 1.0, 1.0];
    let history = [TokenId::new(1), TokenId::new(1), TokenId::new(2)];
    let apply = |stage: SamplingStage| -> Vec<f32> {
        let pipeline = SamplingPipelineBuilder::current()
            .expect("current")
            .then(stage)
            .then(selection(SelectionMethod::Greedy))
            .finish()
            .expect("legal");
        let mut logits = logits_of(&values);
        let mut rng = LogicalRng::root(1);
        let state = GenerationState::start(size(4));
        let mut context = SamplingContext::new(&history, &mut rng, None, &state);
        pipeline
            .sample(&mut logits, &mut context)
            .expect("it selects");
        logits.values().to_vec()
    };
    let repetition = apply(SamplingStage::repetition_penalty(2.0).expect("legal"));
    let frequency = apply(SamplingStage::frequency_penalty(0.5).expect("legal"));
    let presence = apply(SamplingStage::presence_penalty(0.5).expect("legal"));

    // Repetition divides a positive logit once per distinct token.
    assert_eq!(repetition[1], 0.5);
    assert_eq!(repetition[2], 0.5);
    assert_eq!(repetition[3], 1.0);
    // Frequency subtracts once per occurrence: token one appeared twice.
    assert_eq!(frequency[1], 0.0);
    assert_eq!(frequency[2], 0.5);
    // Presence subtracts once whatever the count.
    assert_eq!(presence[1], 0.5);
    assert_eq!(presence[2], 0.5);
    assert_ne!(
        frequency, presence,
        "frequency and presence are the same function"
    );
}

#[test]
fn a_sampling_parameter_out_of_range_is_refused_and_never_clamped() {
    let cases: [(&str, ProcessorRefusal); 6] = [
        (
            "temperature",
            SamplingStage::temperature(-0.1).expect_err("negative"),
        ),
        ("top_k", SamplingStage::top_k(0).expect_err("zero")),
        ("top_p", SamplingStage::top_p(1.7).expect_err("above one")),
        ("min_p", SamplingStage::min_p(0.0).expect_err("zero")),
        (
            "typical",
            SamplingStage::typical(f32::NAN).expect_err("not a number"),
        ),
        (
            "repetition_penalty",
            SamplingStage::repetition_penalty(0.0).expect_err("zero"),
        ),
    ];
    for (parameter, refusal) in cases {
        match refusal {
            ProcessorRefusal::SamplingParameterRefused {
                parameter: named, ..
            } => {
                assert_eq!(named, parameter);
            }
            other => panic!("{parameter} was refused as {other}"),
        }
    }
    // And a clamped value is not silently produced: the legal boundary is accepted unchanged.
    assert_eq!(
        SamplingStage::top_p(1.0).expect("one is legal"),
        SamplingStage::TopP { mass: 1.0 }
    );
}

#[test]
fn a_non_finite_logit_is_refused_and_a_suppressed_one_is_not() {
    assert!(matches!(
        Logits::new(size(2), vec![f32::NAN, 1.0]),
        Err(ProcessorRefusal::NonFiniteLogit { token: 0 })
    ));
    assert!(matches!(
        Logits::new(size(2), vec![f32::INFINITY, 1.0]),
        Err(ProcessorRefusal::NonFiniteLogit { token: 0 })
    ));
    assert!(matches!(
        Logits::new(size(2), vec![1.0]),
        Err(ProcessorRefusal::LogitCountMismatch {
            expected: 2,
            found: 1
        })
    ));
    // `-inf` is legal and is how suppression is spelled.
    let mut logits = Logits::new(size(3), vec![f32::NEG_INFINITY, 1.0, 2.0]).expect("legal");
    logits.suppress(TokenId::new(2)).expect("suppression");
    let candidates = logits.all_candidates().expect("a full mask");
    assert_eq!(
        logits.argmax_in(&candidates).expect("a maximum"),
        TokenId::new(1),
        "a suppressed token won"
    );
    let probabilities = logits
        .probabilities_in(&candidates)
        .expect("a distribution");
    for (token, probability) in &probabilities {
        if token == TokenId::new(1) {
            assert!((probability - 1.0).abs() < 1e-12);
        } else {
            assert_eq!(probability, 0.0, "a suppressed token kept mass");
        }
    }
}

// ---- branches -----------------------------------------------------------------------------------

/// Drives one branch to `steps` tokens with a seeded pipeline.
fn drive_branch(branches: &mut BranchSet, id: BranchId, steps: usize) -> Vec<u32> {
    let pipeline = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::temperature(1.0).expect("legal"))
        .then(selection(SelectionMethod::BestOf { candidates: 4 }))
        .finish()
        .expect("legal");
    let mut branch = branches.detach(id).expect("a branch this set forked");
    let mut produced = Vec::new();
    for step in 0..steps {
        let values: Vec<f32> = (0..6_u32)
            .map(|token| ((token * 5 + step as u32) % 7) as f32 * 0.4)
            .collect();
        let mut logits = logits_of(&values);
        let state = GenerationState::start(size(6));
        let history: Vec<TokenId> = branch.produced().to_vec();
        let draw = {
            let mut context = SamplingContext::new(&history, branch.rng_mut(), None, &state);
            pipeline
                .sample(&mut logits, &mut context)
                .expect("it selects")
        };
        produced.push(draw.token().get());
        let logprob = draw
            .ranked()
            .iter()
            .find(|(token, _)| *token == draw.token())
            .map(|(_, probability)| probability.ln())
            .expect("the token is in its own ranking");
        branch.accept(draw.token(), logprob).expect("an acceptance");
    }
    branches.attach(branch).expect("it belongs to this set");
    produced
}

#[test]
fn branch_rng_deterministic_under_reordering() {
    let root = LogicalRng::root(0xa11ce);
    let prefix = PrefixState::new(vec![TokenId::new(1), TokenId::new(2)]);
    let run_in = |order: &[u32]| -> Vec<(u32, Vec<u32>)> {
        let mut branches = BranchSet::fork(&root, &prefix, 4, BestOfPolicy::CumulativeLogprob)
            .expect("four branches");
        let mut answers: Vec<(u32, Vec<u32>)> = order
            .iter()
            .map(|index| {
                let id = BranchId::new(*index);
                (*index, drive_branch(&mut branches, id, 12))
            })
            .collect();
        answers.sort_by_key(|entry| entry.0);
        answers
    };
    let forwards = run_in(&[0, 1, 2, 3]);
    let backwards = run_in(&[3, 1, 0, 2]);
    let interleaved = run_in(&[2, 0, 3, 1]);
    assert_eq!(
        forwards, backwards,
        "reversing the order branches ran changed their answers"
    );
    assert_eq!(forwards, interleaved);
    // And the branches genuinely differ from each other, so the equality above is not four copies
    // of one sequence.
    let distinct: BTreeSet<&Vec<u32>> = forwards.iter().map(|entry| &entry.1).collect();
    assert!(
        distinct.len() > 1,
        "every branch produced the same tokens, so the streams are not independent"
    );
}

#[test]
fn branch_cow_isolation() {
    let root = LogicalRng::root(7);
    let prefix = PrefixState::new(vec![TokenId::new(1), TokenId::new(2)]);
    let mut branches =
        BranchSet::fork(&root, &prefix, 2, BestOfPolicy::MeanLogprob).expect("two branches");

    // Before any write the two branches share one allocation. If they did not, the copy-on-write
    // claim would be a copy-always claim.
    let left = branches
        .branch(BranchId::new(0))
        .expect("branch zero")
        .prefix()
        .clone();
    let right = branches
        .branch(BranchId::new(1))
        .expect("branch one")
        .prefix()
        .clone();
    assert!(
        left.shares_with(&right),
        "the prefix was copied before any write"
    );
    assert!(
        left.holders() > 2,
        "the fixture is not holding the shared prefix"
    );

    // Two threads write to the two branches at the same time, over the same starting prefix.
    let mut first = branches.detach(BranchId::new(0)).expect("branch zero");
    let mut second = branches.detach(BranchId::new(1)).expect("branch one");
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for token in 10..40_u32 {
                first
                    .accept(TokenId::new(token), -0.5)
                    .expect("an acceptance");
            }
        });
        scope.spawn(|| {
            for token in 100..130_u32 {
                second
                    .accept(TokenId::new(token), -0.25)
                    .expect("an acceptance");
            }
        });
    });

    // Each branch sees its own tokens and none of the other's, and the shared head is intact.
    assert_eq!(first.prefix().len(), 32);
    assert_eq!(second.prefix().len(), 32);
    assert_eq!(
        &first.prefix().tokens()[..2],
        &[TokenId::new(1), TokenId::new(2)]
    );
    assert_eq!(
        &second.prefix().tokens()[..2],
        &[TokenId::new(1), TokenId::new(2)]
    );
    for token in 10..40_u32 {
        assert!(first.prefix().tokens().contains(&TokenId::new(token)));
        assert!(
            !second.prefix().tokens().contains(&TokenId::new(token)),
            "branch one saw branch zero's token {token}"
        );
    }
    for token in 100..130_u32 {
        assert!(second.prefix().tokens().contains(&TokenId::new(token)));
        assert!(
            !first.prefix().tokens().contains(&TokenId::new(token)),
            "branch zero saw branch one's token {token}"
        );
    }
    // The original prefix nobody wrote through is unchanged.
    assert_eq!(prefix.tokens(), &[TokenId::new(1), TokenId::new(2)]);
    assert!(!first.prefix().shares_with(second.prefix()));

    branches.attach(first).expect("it belongs here");
    branches.attach(second).expect("it belongs here");
    branches.assert_isolated().expect("no two branches alias");

    // Best-of picks the better mean logprob, which is branch one at -0.25.
    assert_eq!(
        branches.best().expect("a best branch").id(),
        BranchId::new(1)
    );
}

#[test]
fn a_branch_count_outside_the_bound_is_refused() {
    let root = LogicalRng::root(1);
    let prefix = PrefixState::new(Vec::new());
    assert_eq!(
        BranchSet::fork(&root, &prefix, 0, BestOfPolicy::MeanLogprob).map(|_| ()),
        Err(ProcessorRefusal::BranchCountRefused {
            requested: 0,
            allowed: MAX_BRANCHES
        })
    );
    assert_eq!(
        BranchSet::fork(&root, &prefix, MAX_BRANCHES + 1, BestOfPolicy::MeanLogprob).map(|_| ()),
        Err(ProcessorRefusal::BranchCountRefused {
            requested: MAX_BRANCHES + 1,
            allowed: MAX_BRANCHES
        })
    );
    let mut branches =
        BranchSet::fork(&root, &prefix, 2, BestOfPolicy::MeanLogprob).expect("two branches");
    assert_eq!(
        branches.branch_mut(BranchId::new(2)).map(|_| ()),
        Err(ProcessorRefusal::BranchOutOfRange {
            branch: 2,
            branches: 2
        })
    );
}

// ---- termination --------------------------------------------------------------------------------

#[test]
fn stop_string_across_token_boundary() {
    // The stop string is `\n\nUser:` and no single vocabulary piece spells it: it is split across
    // `\n\nUs` and `er:`. A detector that looked at one token at a time would never see it.
    let stop = "\n\nUser:".to_owned();
    let pieces = ["Wit", "aj", "\n\nUs", "er:", "!"];
    assert!(
        pieces
            .iter()
            .all(|piece| !stop.contains(piece) || piece.len() < stop.len()),
        "the fixture must not contain the whole stop string in one piece"
    );
    assert!(
        !pieces.iter().any(|piece| *piece == stop),
        "no piece is the whole stop string"
    );
    let mut policy =
        TerminationPolicy::new(Vec::new(), TokenId::new(99), 64, vec![stop.clone()], None)
            .expect("a bounded policy");

    let mut emitted = String::new();
    let mut cause = None;
    for (index, piece) in pieces.iter().enumerate() {
        let verdict = policy
            .observe(
                TokenId::new(index as u32),
                &TokenPiece::parse(piece).expect("a legal piece"),
            )
            .expect("the policy answers");
        emitted.push_str(verdict.emitted());
        if let TerminationVerdict::Stop { cause: reason, .. } = verdict {
            cause = Some(reason);
            break;
        }
    }
    assert_eq!(
        cause,
        Some(TerminationCause::Stream(StopReason::StopString(stop))),
        "a stop string spanning two tokens was not detected"
    );
    assert_eq!(
        emitted, "Witaj",
        "the text before the stop string was not exactly what was emitted"
    );
    assert!(
        !policy.emitted().contains("User:"),
        "the stop string itself was emitted"
    );
}

#[test]
fn the_other_termination_conditions_each_fire() {
    let piece = |text: &str| TokenPiece::parse(text).expect("a legal piece");

    // A configured stop token that is not the end of sequence.
    let mut policy =
        TerminationPolicy::new(vec![TokenId::new(5)], TokenId::new(9), 64, Vec::new(), None)
            .expect("bounded");
    policy
        .observe(TokenId::new(1), &piece("a"))
        .expect("answers");
    let verdict = policy
        .observe(TokenId::new(5), &piece("b"))
        .expect("answers");
    assert_eq!(
        verdict,
        TerminationVerdict::Stop {
            cause: TerminationCause::StopToken {
                token: TokenId::new(5)
            },
            emitted: String::new()
        }
    );

    // End of sequence.
    let mut policy =
        TerminationPolicy::new(Vec::new(), TokenId::new(9), 64, Vec::new(), None).expect("bounded");
    let verdict = policy
        .observe(TokenId::new(9), &piece("x"))
        .expect("answers");
    assert!(matches!(
        verdict,
        TerminationVerdict::Stop {
            cause: TerminationCause::Stream(StopReason::EndOfSequence),
            ..
        }
    ));

    // The token budget, counted in tokens actually taken.
    let mut policy =
        TerminationPolicy::new(Vec::new(), TokenId::new(9), 3, Vec::new(), None).expect("bounded");
    let mut stops = 0;
    for index in 0..5_u32 {
        let verdict = policy
            .observe(TokenId::new(index), &piece("a"))
            .expect("answers");
        if verdict.is_stop() {
            stops += 1;
            assert_eq!(
                policy.produced(),
                3,
                "the budget stopped at the wrong count"
            );
            break;
        }
    }
    assert_eq!(stops, 1, "the token budget never fired");

    // Cancellation.
    let mut policy =
        TerminationPolicy::new(Vec::new(), TokenId::new(9), 64, Vec::new(), None).expect("bounded");
    policy
        .observe(TokenId::new(1), &piece("a"))
        .expect("answers");
    policy.cancel();
    let verdict = policy
        .observe(TokenId::new(2), &piece("b"))
        .expect("answers");
    assert!(matches!(
        verdict,
        TerminationVerdict::Stop {
            cause: TerminationCause::Stream(StopReason::Cancelled),
            ..
        }
    ));
    assert_eq!(
        policy.produced(),
        1,
        "a cancelled request took another token"
    );

    // The wall clock, which `StopReason` has no variant for.
    let mut policy = TerminationPolicy::new(
        Vec::new(),
        TokenId::new(9),
        64,
        Vec::new(),
        Some(Duration::from_micros(1)),
    )
    .expect("bounded");
    std::thread::sleep(Duration::from_millis(2));
    let verdict = policy
        .observe(TokenId::new(1), &piece("a"))
        .expect("answers");
    assert!(
        matches!(
            verdict,
            TerminationVerdict::Stop {
                cause: TerminationCause::TimeBudget { .. },
                ..
            }
        ),
        "the wall-clock budget did not fire"
    );

    // A policy with no bound at all is refused.
    assert_eq!(
        TerminationPolicy::new(Vec::new(), TokenId::new(9), 0, Vec::new(), None).map(|_| ()),
        Err(ProcessorRefusal::UnboundedTermination)
    );
    // An empty stop string is refused by the detokenizer that owns stop strings.
    assert!(
        TerminationPolicy::new(Vec::new(), TokenId::new(9), 8, vec![String::new()], None).is_err()
    );
}

// ---- logprobs -----------------------------------------------------------------------------------

#[test]
fn a_capture_identity_invalidates_a_comparison_even_when_the_text_matches() {
    let identity = |tokenizer: &str| {
        CaptureIdentity::seal(
            hash("bundle-1"),
            hash(tokenizer),
            hash("processors-1"),
            hash("prompt-1"),
            hash("settings-1"),
        )
        .expect("an identity")
    };
    let pipeline = SamplingPipelineBuilder::current()
        .expect("current")
        .then(SamplingStage::top_k(3).expect("legal"))
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    let capture_of = |identity: CaptureIdentity| {
        let mut capture = LogprobCapture::under(identity);
        for seed in 0..8_u64 {
            let draw = run(&pipeline, &[0.5, 1.5, 2.5, 3.5], seed);
            capture.record(&draw, 2).expect("a record");
        }
        capture
    };
    let left = capture_of(identity("tokenizer-a"));
    let same = capture_of(identity("tokenizer-a"));
    let other = capture_of(identity("tokenizer-b"));

    // Identical entries, and the comparison across identities is refused rather than answered.
    assert_eq!(
        left.entries(),
        other.entries(),
        "the fixture must produce identical text"
    );
    assert_eq!(left.compare(&same), Ok(true));
    assert!(matches!(
        left.compare(&other),
        Err(ProcessorRefusal::ProcessorIdentityMismatch { .. })
    ));
    assert_eq!(
        left.identity().first_difference(other.identity()),
        Some("the tokenizer")
    );

    // Each of the five parts invalidates the comparison on its own.
    let base = [
        hash("bundle-1"),
        hash("tokenizer-1"),
        hash("processors-1"),
        hash("prompt-1"),
        hash("settings-1"),
    ];
    let names = [
        "the bundle version",
        "the tokenizer",
        "the processors",
        "the prompt",
        "the generation settings",
    ];
    let seal = |parts: &[ContentHash; 5]| {
        CaptureIdentity::seal(
            parts[0].clone(),
            parts[1].clone(),
            parts[2].clone(),
            parts[3].clone(),
            parts[4].clone(),
        )
        .expect("an identity")
    };
    let reference = seal(&base);
    for index in 0..5 {
        let mut moved = base.clone();
        moved[index] = hash("moved");
        let changed = seal(&moved);
        assert_ne!(
            reference.digest(),
            changed.digest(),
            "changing {} left the identity unchanged",
            names[index]
        );
        assert_eq!(reference.first_difference(&changed), Some(names[index]));
    }

    // The logprobs are the ones the token was drawn under, and top-logprobs is bounded by the ask.
    let entry = left.entries().first().expect("a first entry");
    assert!(entry.logprob() <= 0.0, "a logprob is not positive");
    assert_eq!(entry.top().len(), 2);
    assert!(
        entry.top()[0].1 >= entry.top()[1].1,
        "the alternatives are not ranked"
    );
}

// ---- processors and the cache --------------------------------------------------------------------

fn processor_set(version: u32) -> ProcessorSet {
    ProcessorSet::new(vec![
        ProcessorContract::new(
            ProcessorKind::Text,
            "text-normalizer",
            ProcessorVersion::new(version),
            hash("text-config"),
        )
        .expect("a legal contract"),
        ProcessorContract::new(
            ProcessorKind::Image,
            "patch-embedder",
            ProcessorVersion::new(1),
            hash("image-config"),
        )
        .expect("a legal contract"),
    ])
    .expect("a legal set")
}

#[test]
fn processor_version_invalidates_cache() {
    let first = processor_set(1);
    let second = processor_set(2);
    // Identical input in every other respect.
    assert_eq!(first.len(), second.len());
    assert_eq!(
        first.contracts()[0].configuration(),
        second.contracts()[0].configuration()
    );

    let runtime = hash("runtime-schema");
    let input = hash("the-input");
    let left = first
        .preprocessing_cache_key(input.clone(), runtime.clone())
        .expect("a key");
    let right = second
        .preprocessing_cache_key(input.clone(), runtime.clone())
        .expect("a key");
    assert_ne!(
        left.digest(),
        right.digest(),
        "a processor version change left the preprocessing key unchanged"
    );
    assert_eq!(
        left.digest(),
        first
            .preprocessing_cache_key(input.clone(), runtime.clone())
            .expect("a key")
            .digest(),
        "the key is not stable for one processor set"
    );
    // And the input is genuinely in the key, so two inputs under one processor set are two entries.
    assert_ne!(
        left.digest(),
        first
            .preprocessing_cache_key(hash("another-input"), runtime)
            .expect("a key")
            .digest(),
        "two different inputs share one preprocessing entry"
    );

    // And the token prefix key, which also names the processor configuration.
    let tokenizer = hash("tokenizer");
    let template = hash("chat-template");
    let prompt = hash("the-prompt");
    assert_ne!(
        first
            .token_prefix_cache_key(tokenizer.clone(), template.clone(), prompt.clone())
            .expect("a key")
            .digest(),
        second
            .token_prefix_cache_key(tokenizer.clone(), template.clone(), prompt.clone())
            .expect("a key")
            .digest(),
        "a processor version change left the token prefix key unchanged"
    );
    assert_ne!(
        first
            .token_prefix_cache_key(tokenizer.clone(), template.clone(), prompt)
            .expect("a key")
            .digest(),
        first
            .token_prefix_cache_key(tokenizer, template, hash("another-prompt"))
            .expect("a key")
            .digest(),
        "two different prompts share one token prefix entry"
    );

    // The digest that feeds the dependency moves too, which is where the change enters.
    assert_ne!(
        first.preprocessor_config_digest().expect("a digest"),
        second.preprocessor_config_digest().expect("a digest")
    );
}

#[test]
fn a_processor_outside_the_bundle_signature_is_refused() {
    let processors = processor_set(1);
    let covered: Vec<(SignedComponentRole, String, ContentHash)> = processors
        .contracts()
        .iter()
        .map(|contract| {
            (
                SignedComponentRole::Processor,
                contract.name().to_owned(),
                contract.digest().expect("a digest"),
            )
        })
        .collect();
    let coverage =
        AssertedBundleCoverage::asserted(hash("bundle-body"), covered).expect("a coverage set");
    processors
        .require_signed(&coverage)
        .expect("every processor is covered");

    // The same names at a different version are a different set, and the signature does not cover
    // them: the digest is compared, not the name.
    let moved = processor_set(2);
    let refusal = moved
        .require_signed(&coverage)
        .expect_err("the version moved");
    assert!(
        matches!(
            refusal,
            ProcessorRefusal::ComponentNotCoveredBySignature { .. }
        ),
        "an uncovered processor was answered with {refusal}"
    );

    // A coverage set that covers nothing is refused rather than covering everything.
    assert_eq!(
        AssertedBundleCoverage::asserted(hash("bundle-body"), Vec::new()).map(|_| ()),
        Err(ProcessorRefusal::CoverageBodyMismatch)
    );
}

#[test]
fn a_processor_kind_this_build_does_not_know_is_refused() {
    for kind in ProcessorKind::ALL {
        assert_eq!(ProcessorKind::from_code(kind.code()), Some(*kind));
        assert_eq!(ProcessorKind::parse(kind.as_str()), Ok(*kind));
    }
    assert_eq!(ProcessorKind::from_code(77), None);
    assert!(matches!(
        ProcessorKind::parse("olfactory"),
        Err(ProcessorRefusal::UnknownProcessorKind { .. })
    ));
    // Two declarations of one processor.
    let contract = || {
        ProcessorContract::new(
            ProcessorKind::Text,
            "same-name",
            ProcessorVersion::new(1),
            hash("config"),
        )
        .expect("legal")
    };
    assert!(matches!(
        ProcessorSet::new(vec![contract(), contract()]),
        Err(ProcessorRefusal::DuplicateProcessor { .. })
    ));
}

// ---- the sandbox --------------------------------------------------------------------------------

#[test]
fn a_sandbox_budget_of_zero_is_refused_and_a_bound_cannot_be_raised() {
    assert!(matches!(
        SandboxBudget::new(0, 1, 1),
        Err(ProcessorRefusal::SandboxBudgetRefused { subject: "steps" })
    ));
    assert!(matches!(
        SandboxBudget::strict().with_steps(0),
        Err(ProcessorRefusal::SandboxBudgetRefused { .. })
    ));
    let strict = SandboxBudget::strict();
    assert!(strict.with_steps(strict.steps() + 1).is_err());
    assert!(strict.with_output_bytes(strict.output_bytes() + 1).is_err());
    assert!(strict.with_memory_bytes(strict.memory_bytes() + 1).is_err());
}

/// **A render's budget follows the client's content by a constant multiple** (`SandboxBudget::for_content`): no content
/// is `strict`; a megabyte of content may output two more, hold eight more and take a step more a byte.
///
/// **Mutation.** Leave the steps where they were, or drop the strict floor: this fails.
#[test]
fn a_render_budget_follows_the_content() {
    let strict = SandboxBudget::strict();
    assert_eq!(SandboxBudget::for_content(0), strict);
    let big = SandboxBudget::for_content(1 << 20);
    assert_eq!(big.output_bytes(), strict.output_bytes() + (2 << 20));
    assert_eq!(big.memory_bytes(), strict.memory_bytes() + (8 << 20));
    assert_eq!(big.steps(), strict.steps() + (1 << 20));
    assert_eq!(
        SandboxBudget::for_content(u64::MAX).memory_bytes(),
        u64::MAX,
        "saturates, never wraps"
    );
}

#[test]
fn a_sandboxed_evaluation_stops_inside_its_budget() {
    // The step budget: a loop that would run for ever stops at the declared count.
    let budget = SandboxBudget::strict()
        .with_steps(500)
        .expect("lowering is allowed");
    let outcome: crate::error::ProcessorResult<crate::sandbox::SandboxOutcome<()>> =
        Sandbox::new(budget).run(|session| {
            loop {
                session.step()?;
            }
        });
    match outcome {
        Err(ProcessorRefusal::SandboxStepsExhausted { spent, budget }) => {
            assert_eq!(budget, 500);
            assert_eq!(spent, 501, "the counter overshot its own budget");
        }
        other => panic!("an unbounded loop ended as {other:?}"),
    }

    // The output budget, checked before the bytes are kept.
    let budget = SandboxBudget::strict()
        .with_output_bytes(16)
        .expect("lowering is allowed");
    let outcome = Sandbox::new(budget).run(|session| {
        for _ in 0..100 {
            session.step()?;
            session.emit("aaaaaaaa")?;
        }
        Ok(())
    });
    assert!(matches!(
        outcome,
        Err(ProcessorRefusal::SandboxOutputExhausted { budget: 16, .. })
    ));

    // The memory budget.
    let budget = SandboxBudget::strict()
        .with_memory_bytes(64)
        .expect("lowering is allowed");
    let outcome = Sandbox::new(budget).run(|session| {
        for _ in 0..100 {
            session.step()?;
            session.hold(16)?;
        }
        Ok(())
    });
    assert!(matches!(
        outcome,
        Err(ProcessorRefusal::SandboxMemoryExhausted { budget: 64, .. })
    ));
    // Releasing what was held lets the evaluation continue, so the budget is a live charge and not
    // a count of calls.
    let outcome = Sandbox::new(budget).run(|session| {
        for _ in 0..100 {
            session.step()?;
            session.hold(16)?;
            session.release(16);
        }
        Ok(())
    });
    assert!(outcome.is_ok());

    // What a step costs beyond itself is spent too: the bytes copied, emitted, held and read.
    let spent = Sandbox::new(SandboxBudget::strict())
        .run(|session| {
            session.copy(10 * BYTES_COPIED_A_STEP)?;
            session.read(10 * BYTES_READ_A_STEP)?;
            session.hold(10 * BYTES_COPIED_A_STEP)?;
            session.emit(&"x".repeat(10 * BYTES_COPIED_A_STEP as usize))?;
            session.copy(BYTES_COPIED_A_STEP - 1)?;
            Ok(session.steps_left())
        })
        .expect("it stays inside the budget");
    assert_eq!(spent.usage.steps, 40);
    assert_eq!(spent.value, SandboxBudget::strict().steps() - 40);

    // No clock bounds it: an evaluation the host held up for longer than it ever worked is not refused.
    let outcome = Sandbox::new(SandboxBudget::strict()).run(|session| {
        std::thread::sleep(Duration::from_millis(400));
        session.step()
    });
    assert_eq!(outcome.expect("one step").usage.steps, 1);

    // A well-behaved evaluation reports what it spent.
    let outcome = Sandbox::new(SandboxBudget::strict())
        .run(|session| {
            for _ in 0..10 {
                session.step()?;
                session.emit("x")?;
            }
            Ok(7_u32)
        })
        .expect("it stays inside the budget");
    assert_eq!(outcome.value, 7);
    assert_eq!(outcome.output, "xxxxxxxxxx");
    assert_eq!(outcome.usage.steps, 10);
    assert_eq!(outcome.usage.output_bytes, 10);
}

// ---- the closed sets ----------------------------------------------------------------------------

#[test]
fn every_closed_set_round_trips_and_refuses_an_unknown_code() {
    for phase in SamplingPhase::ALL {
        assert_eq!(SamplingPhase::from_code(phase.code()), Some(*phase));
    }
    assert_eq!(SamplingPhase::from_code(99), None);
    // The declared order is the declaration order, and it is the one chapter 21 gives.
    let order = crate::sampling::SamplingOrderVersion::new(SAMPLING_ORDER_SCHEMA_VERSION)
        .canonical_order()
        .expect("this build knows its own version");
    assert_eq!(order, SamplingPhase::ALL);
    assert!(
        crate::sampling::SamplingOrderVersion::new(2)
            .canonical_order()
            .is_none()
    );
    for (index, phase) in order.iter().enumerate() {
        assert_eq!(phase.rank_in(order), Some(index));
    }
    for role in SignedComponentRole::ALL {
        assert_eq!(SignedComponentRole::from_code(role.code()), Some(*role));
    }
    assert_eq!(SignedComponentRole::from_code(88), None);
}

/// A selection method this build does not implement is a refusal, never another method's answer.
///
/// `SelectionMethod::BeamSearch` used to share the argmax arm with `SelectionMethod::Greedy`: a
/// request asking for beam search over three beams got a greedy token, a `beams` field nobody read,
/// and no way of finding out. A variant that silently behaves as another variant is the defect this
/// tree refuses by name, so the method is refused at its constructor instead — and the refusal names
/// what is missing rather than pretending the parameter was out of range.
#[test]
fn beam_search_is_refused_rather_than_answered_as_greedy() {
    // Refused at the one door every selection stage is built through.
    let refusal = SamplingStage::selection(SelectionMethod::BeamSearch { beams: 3 })
        .expect_err("beam search is not implemented in this build");
    assert!(
        matches!(
            refusal,
            ProcessorRefusal::SelectionMethodUnimplemented { .. }
        ),
        "beam search was refused as {refusal}, which does not say it is unimplemented"
    );

    // Greedy over the same logits still answers, so the refusal is about the method and not about
    // the pipeline being unbuildable for some other reason.
    let greedy = SamplingPipelineBuilder::current()
        .expect("current")
        .then(selection(SelectionMethod::Greedy))
        .finish()
        .expect("legal");
    assert_eq!(
        run(&greedy, &[0.0_f32, 1.0, 2.0, 3.0, 4.0], 3).token(),
        TokenId::new(4)
    );

    // A recorded pipeline cannot bring one back in through resume either: the read-back goes
    // through the same constructor. A best-of pipeline is encoded, the recorded selection method is
    // rewritten to beam search in the bytes, and the read-back has to refuse it.
    let recorded = SamplingPipelineBuilder::current()
        .expect("current")
        .then(selection(SelectionMethod::BestOf { candidates: 3 }))
        .finish()
        .expect("legal")
        .checkpoint_body()
        .expect("a pipeline encodes");
    assert!(
        SamplingPipeline::from_checkpoint_body(&recorded).is_ok(),
        "the unmodified recorded body must read back, or the rewrite below proves nothing"
    );
    // `CanonicalWriter::u32` is `b'i'` and four big-endian bytes: stage code 10, method code 3
    // (best-of), width 3.
    let best_of = b"i\x00\x00\x00\x0ai\x00\x00\x00\x03i\x00\x00\x00\x03";
    let at = recorded
        .windows(best_of.len())
        .position(|window| window == best_of)
        .expect("the recorded body carries the selection stage this test rewrites");
    let mut rewritten = recorded.clone();
    // The method word only: code 3 becomes code 2, and the width stays 3 beams.
    rewritten[at + 9] = 2;
    let resumed = SamplingPipeline::from_checkpoint_body(&rewritten)
        .expect_err("a recorded beam search must not read back as a runnable pipeline");
    assert!(
        matches!(
            resumed,
            ProcessorRefusal::SelectionMethodUnimplemented { .. }
        ),
        "a recorded beam search read back as {resumed} rather than as unimplemented"
    );

    // The variant still exists, still round-trips its code and still declares its width — removing
    // it would be a different, silent change to a closed set.
    assert_eq!(SelectionMethod::BeamSearch { beams: 3 }.width(), 3);
    assert_eq!(SelectionMethod::BeamSearch { beams: 3 }.code(), 2);
}

// ---- the truncation stages, against the ranking they replaced ------------------------------------

/// The narrowing stages as they were written before `TF-P02-034`'s cost round, transcribed here so
/// the new ones can be compared against them rather than against a description of them.
///
/// Every line is the old one: rank **everything** by probability, walk the ranking, keep the prefix.
/// It is slow on purpose — it is the definition the fast path has to agree with, and a definition
/// that had been sped up would not be one.
mod ranking_by_the_long_road {
    use super::*;

    /// `Logits::probabilities_in` as it was written before the 2026-08-26 pair-vector round,
    /// transcribed line for line.
    ///
    /// Every candidate is a `(TokenId, f64)` from the first pass onwards: the identifier is stored
    /// beside the logit, the exponential is taken in place over that array and the division by the
    /// total is a third walk of it. The fast path holds the probabilities alone and names a
    /// candidate by its position where the candidate set is the whole vocabulary; this is the
    /// definition it has to agree with, and a definition that had been sped up would not be one.
    ///
    /// It is a free function here rather than a call into the crate, because a reference that
    /// called the implementation under test would compare it against itself.
    pub fn probabilities_in(
        logits: &Logits,
        candidates: &TokenMask,
    ) -> ProcessorResult<Vec<(TokenId, f64)>> {
        let mut peak = f64::NEG_INFINITY;
        let mut weights = Vec::with_capacity(candidates.allowed_count() as usize);
        let whole = candidates.vocabulary() == logits.vocabulary()
            && candidates.allowed_count() == logits.vocabulary().get();
        if whole {
            for (index, value) in logits.values().iter().enumerate() {
                let value = f64::from(*value);
                if value > peak {
                    peak = value;
                }
                weights.push((TokenId::new(index as u32), value));
            }
        } else {
            for token in candidates.allowed_tokens() {
                let value = f64::from(logits.get(token)?);
                if value > peak {
                    peak = value;
                }
                weights.push((token, value));
            }
        }
        if weights.is_empty() {
            return Err(ProcessorRefusal::NoCandidateRemains {
                stage: "the candidate set before selection",
            });
        }
        if peak == f64::NEG_INFINITY {
            return Err(ProcessorRefusal::NoCandidateRemains {
                stage: "suppression, which left every candidate at negative infinity",
            });
        }
        let mut total = 0.0_f64;
        for entry in &mut weights {
            entry.1 = if entry.1 == f64::NEG_INFINITY {
                0.0
            } else {
                (entry.1 - peak).exp()
            };
            total += entry.1;
        }
        if total <= 0.0 || total.is_nan() {
            return Err(ProcessorRefusal::NoCandidateRemains {
                stage: "the softmax, whose mass over the candidates is zero",
            });
        }
        for entry in &mut weights {
            entry.1 /= total;
        }
        Ok(weights)
    }

    pub fn ranked(logits: &Logits, candidates: &TokenMask) -> Vec<(TokenId, f64)> {
        let mut ranked = probabilities_in(logits, candidates)
            .expect("a distribution over a non-empty candidate set");
        ranked.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(left.0.cmp(&right.0))
        });
        ranked
    }

    pub fn top_p(logits: &Logits, candidates: &TokenMask, mass: f64) -> TokenMask {
        let order = ranked(logits, candidates);
        let mut kept = TokenMask::deny_all(candidates.vocabulary());
        let mut cumulative = 0.0_f64;
        for (token, probability) in &order {
            kept.allow(*token).expect("a token of this vocabulary");
            cumulative += probability;
            if cumulative >= mass {
                break;
            }
        }
        kept
    }

    pub fn top_k(logits: &Logits, candidates: &TokenMask, k: u32) -> TokenMask {
        let order = ranked(logits, candidates);
        let mut kept = TokenMask::deny_all(candidates.vocabulary());
        for (token, _) in order.iter().take(k as usize) {
            kept.allow(*token).expect("a token of this vocabulary");
        }
        kept
    }

    pub fn min_p(logits: &Logits, candidates: &TokenMask, fraction: f64) -> TokenMask {
        let order = ranked(logits, candidates);
        let floor = order
            .first()
            .map(|entry| entry.1)
            .expect("a best candidate")
            * fraction;
        let mut kept = TokenMask::deny_all(candidates.vocabulary());
        for (token, probability) in &order {
            if *probability >= floor {
                kept.allow(*token).expect("a token of this vocabulary");
            }
        }
        kept
    }

    /// The draw, transcribed: a point in the unit interval walked down the ranking.
    pub fn draw(order: &[(TokenId, f64)], rng: &mut LogicalRng) -> TokenId {
        let point = rng.next_unit().expect("a unit draw");
        let mut cumulative = 0.0_f64;
        for (token, probability) in order {
            cumulative += probability;
            if point < cumulative {
                return *token;
            }
        }
        order.last().map(|entry| entry.0).expect("a last candidate")
    }
}

/// The rows the truncation stages are compared on.
///
/// Each one is a shape that separates a threshold from a ranking somewhere: the flat row makes every
/// candidate a tie, the tied pair puts the tie exactly on the boundary, the dominant row puts almost
/// all the mass on one token, the ramp is the shape the cost harness measures, and the scrambled row
/// is the same ramp with its order destroyed. Two of them are longer than
/// `SMALLEST_ESTIMATED_POOL`, because a row shorter than that never reaches the estimator at all.
fn truncation_rows() -> Vec<(&'static str, Vec<f32>)> {
    let mut rows = vec![
        ("flat-8", vec![1.5_f32; 8]),
        (
            "tie-on-the-boundary",
            vec![3.0, 2.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0],
        ),
        ("one-dominant", vec![40.0, 1.0, 0.5, 0.25, 0.0, -1.0]),
        (
            "suppressed-and-tied",
            vec![f32::NEG_INFINITY, 2.0, 2.0, f32::NEG_INFINITY, 2.0, 1.0],
        ),
        ("two", vec![0.0, 0.0]),
        ("flat-large", vec![0.75_f32; 6_000]),
    ];
    // The row the cost harness uses, at a length that reaches the estimator, and the same values in
    // an order chosen to be nothing like sorted.
    let ramp: Vec<f32> = (0..9_001_u32)
        .map(|token| 2.0 - 0.000_01 * token as f32)
        .collect();
    let mut scrambled = ramp.clone();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    for index in (1..scrambled.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        scrambled.swap(index, (state % (index as u64 + 1)) as usize);
    }
    rows.push(("ramp-9001", ramp));
    rows.push(("scrambled-9001", scrambled));
    rows
}

/// The candidate sets the pool is compared over.
///
/// The whole vocabulary is the shape that costs anything and the shape where a candidate's position
/// is its own identifier — the one the fast path stops storing. The narrowed ones are the shape
/// where the position and the token are different numbers, and they are chosen so that the two
/// disagree everywhere they could: an offset of one, a stride, a single survivor, and a suffix.
fn candidate_sets(logits: &Logits, values: &[f32]) -> Vec<(&'static str, TokenMask)> {
    let vocabulary = size(values.len() as u32);
    let mut sets = vec![("whole", logits.all_candidates().expect("a full mask"))];
    let last = values.len().saturating_sub(1);
    for (name, keep) in [
        ("all-but-the-first", (1..values.len()).collect::<Vec<_>>()),
        ("every-other", (0..values.len()).step_by(2).collect()),
        ("the-last-alone", vec![last]),
        ("the-tail", (values.len() / 2..values.len()).collect()),
    ] {
        let mut mask = TokenMask::deny_all(vocabulary);
        for index in keep {
            mask.allow(TokenId::new(index as u32))
                .expect("a token of this vocabulary");
        }
        if !mask.is_empty() {
            sets.push((name, mask));
        }
    }
    sets
}

/// The pool the pair vector was, and the pool it is now, on the same rows and the same candidate
/// sets — compared as whole distributions rather than as the answers drawn out of them.
///
/// The comparison is on `f64::to_bits`, not on a tolerance. This is a change of representation and
/// not of arithmetic: a probability that came back one unit in the last place away would be a
/// different engine even where the same token fell out of it, and the previous round in this area
/// recorded a mutation that passed on the token in every one of 456 cases and was killed only by
/// the whole-row assertion.
#[test]
fn the_pool_of_probabilities_answers_what_the_pool_of_pairs_answered() {
    let mut compared = 0_u32;
    let mut narrowed = 0_u32;
    for (name, values) in truncation_rows() {
        let logits = logits_of(&values);
        for (shape, candidates) in candidate_sets(&logits, &values) {
            let expected = ranking_by_the_long_road::probabilities_in(&logits, &candidates)
                .expect("the road that copied answers on every one of these rows");
            let actual = logits
                .probabilities_in(&candidates)
                .expect("the road that does not copy answers wherever the other one does");

            assert_eq!(
                actual.len(),
                expected.len(),
                "{name}/{shape}: the pool holds a different number of candidates"
            );
            let taken: Vec<(TokenId, u64)> = actual
                .iter()
                .map(|(token, probability)| (token, probability.to_bits()))
                .collect();
            let wanted: Vec<(TokenId, u64)> = expected
                .iter()
                .map(|(token, probability)| (*token, probability.to_bits()))
                .collect();
            assert_eq!(
                taken, wanted,
                "{name}/{shape}: the distribution is not the distribution the pairs carried"
            );

            // The three ways a consumer reads the pool have to say the same thing as the walk that
            // names every candidate, because each of them is a separate walk in the source.
            let bare: Vec<u64> = actual
                .probabilities()
                .iter()
                .map(|probability| probability.to_bits())
                .collect();
            assert_eq!(
                bare,
                wanted.iter().map(|entry| entry.1).collect::<Vec<_>>(),
                "{name}/{shape}: the probabilities alone differ from the named walk"
            );
            let consumed: Vec<(TokenId, u64)> = actual
                .clone()
                .into_pairs()
                .into_iter()
                .map(|(token, probability)| (token, probability.to_bits()))
                .collect();
            assert_eq!(
                consumed, wanted,
                "{name}/{shape}: the pool consumed into pairs differs from the walk over it"
            );
            for threshold in [0.0_f64, 1e-300, 1e-9, 0.001, 0.25, 0.5, 1.0] {
                let above: Vec<(TokenId, u64)> = actual
                    .above(threshold)
                    .into_iter()
                    .map(|(token, probability)| (token, probability.to_bits()))
                    .collect();
                let reference: Vec<(TokenId, u64)> = expected
                    .iter()
                    .filter(|(_, probability)| *probability >= threshold)
                    .map(|(token, probability)| (*token, probability.to_bits()))
                    .collect();
                assert_eq!(
                    above, reference,
                    "{name}/{shape}: the head above {threshold} is not the filtered ranking"
                );
            }
            compared += 1;
            if shape != "whole" {
                narrowed += 1;
            }
        }
    }
    assert_eq!(compared, 8 * 5, "the comparison did not cover the rows");
    assert_eq!(
        narrowed,
        8 * 4,
        "every row must also be compared on a candidate set whose positions are not its tokens"
    );
}

/// A row both roads refuse, refused the same way and for the same stated reason.
///
/// The refusals are three and they are ordered: an empty candidate set, a set every stage
/// suppressed, and a total that came out at zero. The fast path checks them in the same order,
/// because which of them a caller is told about is part of the answer.
#[test]
fn a_pool_the_pairs_refused_is_refused_by_both_roads() {
    let vocabulary = size(4);
    let suppressed = Logits::new(
        vocabulary,
        vec![
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ],
    )
    .expect("`-inf` is a legal logit");
    let live = logits_of(&[1.0, 2.0, 3.0, 4.0]);
    let empty = TokenMask::deny_all(vocabulary);
    let mut one_suppressed = TokenMask::deny_all(vocabulary);
    one_suppressed
        .allow(TokenId::new(0))
        .expect("a token of this vocabulary");

    let cases: Vec<(&str, &Logits, &TokenMask)> = vec![
        ("every candidate suppressed", &suppressed, {
            static WHOLE: std::sync::OnceLock<TokenMask> = std::sync::OnceLock::new();
            WHOLE.get_or_init(|| TokenMask::allow_all(size(4)))
        }),
        ("one suppressed candidate", &suppressed, &one_suppressed),
        ("no candidate at all", &live, &empty),
    ];
    let mut compared = 0_u32;
    for (label, logits, candidates) in cases {
        let expected = ranking_by_the_long_road::probabilities_in(logits, candidates);
        let actual = logits.probabilities_in(candidates);
        match (expected, actual) {
            (Err(wanted), Err(found)) => assert_eq!(
                format!("{wanted}"),
                format!("{found}"),
                "{label}: the two roads refused for different reasons"
            ),
            (wanted, found) => panic!(
                "{label}: one road refused and the other did not ({:?} against {:?})",
                wanted.map(|pool| pool.len()),
                found.map(|pool| pool.len())
            ),
        }
        compared += 1;
    }
    assert_eq!(compared, 3, "the refusal comparison did not run");
}

#[test]
fn the_shortened_top_p_keeps_the_set_the_full_ranking_kept() {
    // Masses either side of every interesting boundary: below the smallest probability of a large
    // flat row, in the middle, and so close to one that the answer is the whole vocabulary.
    let masses = [1e-9_f64, 0.000_1, 0.1, 0.5, 0.9, 0.999, 0.999_999_999, 1.0];
    let mut compared = 0_u32;
    for (name, values) in truncation_rows() {
        let logits = logits_of(&values);
        let candidates = logits.all_candidates().expect("a full mask");
        for mass in masses {
            let expected = ranking_by_the_long_road::top_p(&logits, &candidates, mass);
            let pipeline = SamplingPipelineBuilder::current()
                .expect("current")
                .then(
                    SamplingStage::top_p(mass as f32).unwrap_or(SamplingStage::TopP { mass: 1.0 }),
                )
                .then(selection(SelectionMethod::Seeded))
                .finish()
                .expect("a legal pipeline");
            // The stage carries an `f32`; the comparison has to be against the mass the stage
            // actually runs, not the `f64` the reference was handed.
            let SamplingStage::TopP { mass: installed } = pipeline.stages()[0] else {
                panic!("the first stage is the nucleus");
            };
            let expected = if f64::from(installed) == mass {
                expected
            } else {
                ranking_by_the_long_road::top_p(&logits, &candidates, f64::from(installed))
            };
            for seed in [0_u64, 1, 7, 0xa11ce, u64::MAX] {
                let state = GenerationState::start(size(values.len() as u32));
                let mut rng = LogicalRng::root(seed);
                let mut row = logits.clone();
                let draw = {
                    let mut context = SamplingContext::new(&[], &mut rng, None, &state);
                    pipeline.sample(&mut row, &mut context).expect("a draw")
                };
                let mut reference_rng = LogicalRng::root(seed);
                let reference_order = ranking_by_the_long_road::ranked(&logits, &expected);
                let reference_token =
                    ranking_by_the_long_road::draw(&reference_order, &mut reference_rng);
                assert_eq!(
                    draw.candidate_digest(),
                    &expected.digest().expect("a mask digest"),
                    "{name} at mass {mass}: the nucleus is not the set the full ranking kept"
                );
                assert_eq!(
                    draw.ranked(),
                    reference_order.as_slice(),
                    "{name} at mass {mass}: the distribution drawn from differs"
                );
                assert_eq!(
                    draw.token(),
                    reference_token,
                    "{name} at mass {mass} seed {seed}: a different token was selected"
                );
                compared += 1;
            }
        }
    }
    // The loop above has to have run: an empty comparison passes every assertion in it.
    assert_eq!(compared, 8 * 8 * 5, "the comparison did not cover the rows");
}

#[test]
fn the_shortened_top_k_and_min_p_keep_the_sets_the_full_ranking_kept() {
    let mut compared = 0_u32;
    for (name, values) in truncation_rows() {
        let logits = logits_of(&values);
        let candidates = logits.all_candidates().expect("a full mask");
        for k in [1_u32, 2, 3, 8, 64, 5_000, u32::MAX] {
            let expected = ranking_by_the_long_road::top_k(&logits, &candidates, k);
            let pipeline = SamplingPipelineBuilder::current()
                .expect("current")
                .then(SamplingStage::top_k(k).expect("a legal k"))
                .then(selection(SelectionMethod::Greedy))
                .finish()
                .expect("a legal pipeline");
            let state = GenerationState::start(size(values.len() as u32));
            let mut rng = LogicalRng::root(3);
            let mut row = logits.clone();
            let draw = {
                let mut context = SamplingContext::new(&[], &mut rng, None, &state);
                pipeline.sample(&mut row, &mut context).expect("a draw")
            };
            assert_eq!(
                draw.candidate_digest(),
                &expected.digest().expect("a mask digest"),
                "{name} at k {k}: top-k kept a different set"
            );
            compared += 1;
        }
        for fraction in [0.000_1_f64, 0.05, 0.5, 0.9, 1.0] {
            let expected = ranking_by_the_long_road::min_p(&logits, &candidates, fraction);
            let stage = SamplingStage::min_p(fraction as f32).expect("a legal fraction");
            let SamplingStage::MinP {
                fraction: installed,
            } = stage
            else {
                panic!("a min-p stage");
            };
            let expected = if f64::from(installed) == fraction {
                expected
            } else {
                ranking_by_the_long_road::min_p(&logits, &candidates, f64::from(installed))
            };
            let pipeline = SamplingPipelineBuilder::current()
                .expect("current")
                .then(stage)
                .then(selection(SelectionMethod::Greedy))
                .finish()
                .expect("a legal pipeline");
            let state = GenerationState::start(size(values.len() as u32));
            let mut rng = LogicalRng::root(3);
            let mut row = logits.clone();
            let draw = {
                let mut context = SamplingContext::new(&[], &mut rng, None, &state);
                pipeline.sample(&mut row, &mut context).expect("a draw")
            };
            assert_eq!(
                draw.candidate_digest(),
                &expected.digest().expect("a mask digest"),
                "{name} at min-p {fraction}: min-p kept a different set"
            );
            compared += 1;
        }
    }
    assert_eq!(
        compared,
        8 * (7 + 5),
        "the comparison did not cover the rows"
    );
}

#[test]
fn a_temperature_scales_every_candidate_the_way_a_get_and_a_set_did() {
    // The stage no longer walks the candidates through `get` and `set`. What it does instead has to
    // be the same arithmetic, including on the values that are not ordinary: a suppressed token,
    // a zero, a negative, and one large enough that a small temperature overflows it.
    let values = vec![f32::NEG_INFINITY, 0.0, -3.5, 2.25, 1e38, 7.0];
    for temperature in [0.5_f32, 0.7, 1.0, 2.0, 1e-6] {
        let mut expected = logits_of(&values);
        let candidates = expected.all_candidates().expect("a full mask");
        let mut refusal = None;
        for token in candidates.allowed_tokens() {
            let value = expected.get(token).expect("a candidate");
            if let Err(found) = expected.set(token, value / temperature) {
                refusal = Some(found);
                break;
            }
        }
        let mut actual = logits_of(&values);
        let answer = actual.divide_in(&candidates, temperature);
        match (refusal, answer) {
            (None, Ok(())) => assert_eq!(
                actual
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "temperature {temperature} scaled the row differently"
            ),
            (Some(expected_refusal), Err(found)) => assert_eq!(
                format!("{expected_refusal}"),
                format!("{found}"),
                "temperature {temperature} refused for a different reason"
            ),
            (expected_refusal, answer) => panic!(
                "temperature {temperature}: one path refused and the other did not \
                 ({expected_refusal:?} against {answer:?})"
            ),
        }
    }
}

#[test]
fn a_ranking_that_runs_out_before_the_answer_is_reported_rather_than_kept() {
    // The estimate in `ordered_head` is allowed to hand the walk a prefix that is too short. What
    // is not allowed is answering from it anyway: a nucleus built from a prefix that never reached
    // the mass is a smaller nucleus than the ranking keeps, and nothing downstream would notice.
    // This is the report that makes the estimate safe, tested on its own rather than through the
    // luck of a row that happens to trigger it.
    let values = vec![3.0_f32, 2.0, 1.0, 0.0, -1.0, -2.0];
    let logits = logits_of(&values);
    let candidates = logits.all_candidates().expect("a full mask");
    let ranking = ranking_by_the_long_road::ranked(&logits, &candidates);
    let vocabulary = size(values.len() as u32);

    // The whole ranking answers both questions.
    assert!(
        crate::sampling::prefix_answering(&ranking, crate::sampling::Head::Mass(0.99), vocabulary)
            .expect("a walk")
            .is_some(),
        "the full ranking did not reach a mass its own total exceeds"
    );
    assert!(
        crate::sampling::prefix_answering(&ranking, crate::sampling::Head::Count(4), vocabulary)
            .expect("a walk")
            .is_some()
    );

    // Two heads that cannot: one too short to reach the mass, one too short to hold `k`.
    let one = &ranking[..1];
    assert!(
        crate::sampling::prefix_answering(one, crate::sampling::Head::Mass(0.99), vocabulary)
            .expect("a walk")
            .is_none(),
        "a one-entry head claimed to carry 99% of the mass"
    );
    assert!(
        crate::sampling::prefix_answering(one, crate::sampling::Head::Count(4), vocabulary)
            .expect("a walk")
            .is_none(),
        "a one-entry head claimed to carry four candidates"
    );
    // And the boundary is the answer itself and not one either side of it: the head holding
    // exactly `k` answers for `k`, and the same head does not answer for `k + 1`.
    let four = &ranking[..4];
    assert!(
        crate::sampling::prefix_answering(four, crate::sampling::Head::Count(4), vocabulary)
            .expect("a walk")
            .is_some()
    );
    assert!(
        crate::sampling::prefix_answering(four, crate::sampling::Head::Count(5), vocabulary)
            .expect("a walk")
            .is_none()
    );
}

// ---------------------------------------------------------------------------
// The rule `Logits::new` applies to a row, before and after it stopped branching
// ---------------------------------------------------------------------------

/// The refusal rule of [`Logits::new`] **as it stood before 2026-08-26**, transcribed.
///
/// One `if` per element with a conditional return out of the loop. It is here so the fold that
/// replaced it is compared against the code it replaced rather than against a description of it.
fn the_rule_before_the_fold(values: &[f32]) -> Option<u32> {
    for (index, value) in values.iter().enumerate() {
        if value.is_nan() || *value == f32::INFINITY {
            return Some(index as u32);
        }
    }
    None
}

/// What `Logits::new` did with a row, reduced to what a comparison needs: the refused token, or
/// nothing where the row was admitted.
fn admission_of(values: &[f32]) -> Option<u32> {
    let limits = tenta_structured_output::limits::GrammarLimits::strict();
    let size = tenta_structured_output::VocabularySize::new(
        u32::try_from(values.len()).expect("a row a token identifier can name"),
        &limits,
    )
    .expect("a vocabulary");
    match Logits::new(size, values.to_vec()) {
        Ok(_) => None,
        Err(ProcessorRefusal::NonFiniteLogit { token }) => Some(token),
        Err(other) => panic!("a row was refused for something other than its values: {other}"),
    }
}

/// A deterministic stream, so this file's fuzz is the same fuzz on every machine and every run.
fn next_bits(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as u32
}

/// **The fold refuses the same rows the branch refused, and names the same token.**
///
/// `Logits::new` walked the row with `value.is_nan() || *value == f32::INFINITY` and returned on
/// the first offender. That loop cost `45 µs` of every sampled decode step at
/// `qwen38-27b-Q4_K_M`'s 248 320 logits, because the conditional return stops it vectorising; it
/// is now a branch-free fold that answers *whether* the row holds an offender, and only a row that
/// does is walked a second time — by the transcribed rule itself — to name one. See
/// `evidence/TF-P02-034/the-row-was-copied-three-times.md`.
///
/// The check was not moved and not weakened, so this test is about one thing: that the two rules
/// are the same rule. Three passes over the claim:
///
/// - **Every class of `f32` there is.** All 512 sign-and-exponent combinations against four
///   mantissas — zero, one, the top bit, and all ones — which covers `+0`, `-0`, subnormals,
///   every normal magnitude, both infinities and both signs of quiet and signalling `NaN`.
/// - **A quarter of a million raw bit patterns**, drawn from a fixed stream, so nothing about the
///   above enumeration's structure can be what makes the two agree.
/// - **Position.** An offender at the first token, in the middle, at the last, and two offenders
///   in one row where only the first may be named.
#[test]
fn the_folded_admission_refuses_what_the_branch_refused() {
    let mut compared = 0_u32;
    let mut refused = 0_u32;
    let mantissas = [0x0000_0000_u32, 0x0000_0001, 0x0040_0000, 0x007f_ffff];
    for sign in 0..2_u32 {
        for exponent in 0..256_u32 {
            for mantissa in mantissas {
                let bits = (sign << 31) | (exponent << 23) | mantissa;
                let value = f32::from_bits(bits);
                // Alone, and beside two ordinary logits, so a row of length one is not the only
                // shape the two rules are compared on.
                for row in [vec![value], vec![-1.0, value, 2.0]] {
                    let expected = the_rule_before_the_fold(&row);
                    assert_eq!(
                        admission_of(&row),
                        expected,
                        "bits {bits:#010x} in a row of {} disagreed",
                        row.len()
                    );
                    compared += 1;
                    refused += u32::from(expected.is_some());
                }
            }
        }
    }
    assert_eq!(compared, 4096, "the enumeration did not run");
    assert!(
        refused > 0,
        "the enumeration refused nothing, so it proves nothing about refusal"
    );

    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut fuzzed = 0_u32;
    let mut fuzz_refused = 0_u32;
    for _ in 0..250_000 {
        let row = [
            f32::from_bits(next_bits(&mut state)),
            f32::from_bits(next_bits(&mut state)),
            f32::from_bits(next_bits(&mut state)),
            f32::from_bits(next_bits(&mut state)),
        ];
        let expected = the_rule_before_the_fold(&row);
        assert_eq!(
            admission_of(&row),
            expected,
            "a drawn row disagreed: {:?}",
            row.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        );
        fuzzed += 1;
        fuzz_refused += u32::from(expected.is_some());
    }
    assert_eq!(fuzzed, 250_000);
    assert!(
        fuzz_refused > 100,
        "only {fuzz_refused} drawn rows were refused, so the fuzz barely exercised the refusal"
    );

    // Position, and the rule that the *first* offender is the one named.
    let placed: [(Vec<f32>, Option<u32>); 6] = [
        (vec![f32::INFINITY, 1.0, 2.0], Some(0)),
        (vec![1.0, f32::NAN, 2.0], Some(1)),
        (vec![1.0, 2.0, f32::INFINITY], Some(2)),
        (vec![1.0, f32::NAN, f32::INFINITY], Some(1)),
        (vec![1.0, f32::INFINITY, f32::NAN], Some(1)),
        // The one all-ones exponent this type admits, because it is how a suppressed token is
        // spelled and every comparison the pipeline makes still works on it.
        (vec![f32::NEG_INFINITY, 1.0, 2.0], None),
    ];
    for (row, expected) in placed {
        assert_eq!(
            the_rule_before_the_fold(&row),
            expected,
            "the transcribed rule"
        );
        assert_eq!(admission_of(&row), expected, "the fold");
    }
}

/// **A row that came in comes out unchanged, and it comes out without being copied.**
///
/// `Logits::into_values` is what the serving core's step 19 writes the transformed row back with,
/// in place of `values.values().to_vec()`. The property that makes the two interchangeable is the
/// only one asserted: the vector is the same numbers, bit for bit, including a suppressed `-inf`.
#[test]
fn a_consumed_row_is_the_row_the_type_held() {
    let limits = tenta_structured_output::limits::GrammarLimits::strict();
    let size = tenta_structured_output::VocabularySize::new(5, &limits).expect("a vocabulary");
    let row = vec![1.5, -0.25, f32::NEG_INFINITY, 0.0, -0.0];
    let values = Logits::new(size, row.clone()).expect("an admissible row");
    let held: Vec<u32> = values
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let taken: Vec<u32> = values
        .into_values()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(taken, held, "the consumed row is not the row the type held");
    assert_eq!(
        taken,
        row.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        "the consumed row is not the row that was admitted"
    );
}
