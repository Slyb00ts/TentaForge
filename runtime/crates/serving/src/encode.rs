// =============================================================================
// File: encode.rs
// Description: Chapter 38.2: the encoder flow, which has no decode loop, no logical state and no
//              KV budget — and no way of taking one.
// Example: let pooled = run_encoder_flow(&request, &context, &resolved, &tokens, ..)?;
// =============================================================================

//! Chapter 38.2 lists eleven steps and then says what a pure encoder does **not** have: no prefill
//! in the autoregressive sense, no `LogicalStateHandle`, and no handoff, decode, speculation or
//! state-publication step. The card asks for a test proving the absence rather than a comment
//! claiming it.
//!
//! The proof is structural and has three parts, none of which is an assertion at run time.
//!
//! **There is no `RequestFlow` here.** This function never calls `FlowRuntime::open`, so it never
//! reaches `ReservationSet::complete` — the constructor that demands all five reservations
//! including `ReservationKind::State` — and never reaches `SlotRegistry::acquire`. A KV budget
//! cannot be taken by code that does not call the thing that takes one.
//!
//! **The contract it runs against cannot say "state".** [`crate::ports::EncoderModel`] has two
//! methods: one takes tokens and returns pooled activations, the other reports versions. There is
//! no `StateId`, no `StateVersion`, no commit and no publication anywhere in its signature.
//!
//! **The result cache is keyed by preprocessing and embedding inputs only.**
//! [`ResultCacheKey::of`] lists exactly what enters the digest, and the list is the value the test
//! reads — so "the key carries no State or KV dependency" is checked against the code rather than
//! against a sentence about the code.
//!
//! ## What this is not
//!
//! It is not the encoder-decoder flow. Chapter 38.2's last paragraphs describe `EncoderOutputState`
//! shared read-only with a decoder, and that **does** have versioned state; the card puts it out of
//! scope, and there is no variant here that would let a caller ask for it by accident.

use crate::error::{ServingRefusal, ServingResult};
use crate::measure::EmissionTimeline;
use crate::ports::{EmbeddingResultCache, EncoderModel, ResolvedModel};
use crate::request::{ServiceClass, ServingRequest, ServingTrace};
use std::time::Instant;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::identity::OutputSequence;
use tenta_request_runtime::step::FlowStep;
use tenta_security::{SecurityContext, SecurityRefusal};

/// The versions of the two steps that turned a request's text into tokens.
///
/// Named here because chapter 38.2's cache key is a **preprocessing/embedding** dependency set, and
/// these two are the preprocessing half. They come from the ports rather than from `PinnedVersions`
/// because they are what the ports reported doing, not what the model declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreprocessingVersions {
    pub template: ContentHash,
    pub tokenizer: ContentHash,
}

/// Which class of dependency an input of the result-cache key belongs to.
///
/// Chapter 38.2: "the result cache uses a preprocessing/embedding-class dependency set, not
/// State/KV." The enum has exactly the classes that sentence permits and no others, so a State or
/// KV input cannot be added to the key without adding a variant here first — which is a change a
/// reviewer sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResultKeyInput {
    /// The pinned model version the encoder is serving.
    ModelVersion,
    /// The version of the chat template that prepared the text. A preprocessing dependency.
    TemplateVersion,
    /// The version of the tokenizer that produced the identifiers. A preprocessing dependency.
    TokenizerVersion,
    /// Which encoder service was asked for. An embedding and a reranking score of one input are
    /// different answers, and one cache entry for both would return the wrong one.
    ServiceClass,
    /// How the answer was produced: a pooled vector, or a cross-encoder's score together with the
    /// logit ids it reads. A deployment that pools and one that scores pairs can serve the same
    /// model with the same preprocessing; without this input, one cache shared by both could return
    /// a pooled vector's first word as a score (TF-P02-079 review, LOW-2).
    ScoringMode,
    /// The token identifiers of one input.
    InputTokens,
}

impl ResultKeyInput {
    /// Everything that enters the key, in the order it enters it.
    pub const ORDER: &'static [Self] = &[
        Self::ModelVersion,
        Self::TemplateVersion,
        Self::TokenizerVersion,
        Self::ServiceClass,
        Self::ScoringMode,
        Self::InputTokens,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelVersion => "model-version",
            Self::TemplateVersion => "template-version",
            Self::TokenizerVersion => "tokenizer-version",
            Self::ServiceClass => "service-class",
            Self::ScoringMode => "scoring-mode",
            Self::InputTokens => "input-tokens",
        }
    }
}

/// The digest an encoder result is cached under, and the list of what went into it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultCacheKey {
    digest: ContentHash,
    inputs: Vec<ResultKeyInput>,
}

impl ResultCacheKey {
    /// The domain the digest is separated by, so an encoder key can never collide with any other
    /// hash in this tree.
    const DOMAIN: &'static str = "serving-encoder-result-key";
    /// Version 2 added [`ResultKeyInput::ScoringMode`]; a version-1 digest never equals a
    /// version-2 one, so no entry written before it is read as one written after.
    const DOMAIN_VERSION: u32 = 2;

    /// Builds the key from exactly [`ResultKeyInput::ORDER`], in that order.
    ///
    /// `cross_encoder` is `None` for a pooled answer and the scorer's logit selection for a
    /// cross-encoder's score.
    pub fn of(
        service: ServiceClass,
        resolved: &ResolvedModel,
        preprocessing: &PreprocessingVersions,
        cross_encoder: Option<&[u32]>,
        tokens: &[u32],
    ) -> ServingResult<Self> {
        let versions = resolved.versions.text()?;
        // Only the two encoder classes have a result-cache entry; the key bytes of both are
        // unchanged. A generation or tensor-graph class is refused before the writer exists.
        if !matches!(service, ServiceClass::Embedding | ServiceClass::Reranking) {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "a result-cache key outside an encoder request",
            });
        }
        let mut writer = CanonicalWriter::new();
        writer.text(Self::DOMAIN);
        // Every input `ResultKeyInput::ORDER` names, in that order, and nothing else.
        writer.digest(versions.model());
        writer.digest(&preprocessing.template);
        writer.digest(&preprocessing.tokenizer);
        writer.text(service.as_str());
        match cross_encoder {
            None => writer.text("pooled"),
            Some(selection) => {
                writer.text("cross-encoder");
                writer.u64(selection.len() as u64);
                for id in selection {
                    writer.u32(*id);
                }
            }
        }
        writer.u64(tokens.len() as u64);
        for token in tokens {
            writer.u32(*token);
        }
        let schema = SchemaId::new(Self::DOMAIN, Self::DOMAIN_VERSION)
            .map_err(|error| ServingRefusal::Authorization(SecurityRefusal::Core(error)))?;
        let digest = writer.hash(schema).map_err(ServingRefusal::Flow)?;
        Ok(Self {
            digest,
            inputs: ResultKeyInput::ORDER.to_vec(),
        })
    }

    #[must_use]
    pub const fn digest(&self) -> &ContentHash {
        &self.digest
    }

    /// What went into the digest. Read by `encoder_flow_has_no_kv_budget`, which checks that the
    /// list is exactly the preprocessing and embedding classes.
    #[must_use]
    pub fn inputs(&self) -> &[ResultKeyInput] {
        &self.inputs
    }
}

/// What one encoder request produced.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderOutcome {
    service: ServiceClass,
    /// One pooled vector per input, in the order the inputs arrived.
    pooled: Vec<Vec<f32>>,
    /// For a reranking request, the score of each document against the first input.
    scores: Vec<f32>,
    /// Which inputs were answered from the result cache.
    cache_hits: Vec<usize>,
    /// The tokens every input of this request was encoded as, summed: the usage an encoder answer
    /// reports, cache hits included, because the client sent them either way.
    prompt_tokens: usize,
    key_inputs: Vec<ResultKeyInput>,
}

impl EncoderOutcome {
    #[must_use]
    pub const fn service(&self) -> ServiceClass {
        self.service
    }

    #[must_use]
    pub fn pooled(&self) -> &[Vec<f32>] {
        &self.pooled
    }

    #[must_use]
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    #[must_use]
    pub fn cache_hits(&self) -> &[usize] {
        &self.cache_hits
    }

    /// The tokens every input of this request was encoded as, summed.
    #[must_use]
    pub const fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// The dependency classes the result cache keyed on. Chapter 38.2's "preprocessing/embedding
    /// dependency set, not State/KV", as a value rather than as a claim.
    #[must_use]
    pub fn key_inputs(&self) -> &[ResultKeyInput] {
        &self.key_inputs
    }
}

/// **A request's encoder flow after its first steps** (TF-P02-105): a listwise reranker's one prompt
/// (run whole by [`run_encoder_flow`]), or a pointwise request whose cache misses wait for a
/// forward pass.
#[derive(Debug)]
pub(crate) enum EncoderFlow {
    /// A listwise reranking request: one prompt, its own word. It is never packed with others.
    Listwise,
    /// Embedding, pooled-cosine reranking or cross-encoder pairs.
    Pointwise(PointwiseFlow),
}

/// **Steps 5 to 7 of one pointwise encoder request, held between the lookup and the forward pass**
/// (TF-P02-105): the fingerprint and the cache lookup of every input are done, and what the cache
/// did not answer waits for a forward pass. The pass may be this request's alone
/// ([`run_encoder_flow`]) or shared with other requests' misses of the same kind
/// ([`crate::entry::ServingEntry::finish_next_encode`]); either way [`finish_encoder_flow`] takes the vectors
/// the pass answered, so a request's steps 9 to 11 are one code for both.
#[derive(Debug)]
pub(crate) struct PointwiseFlow {
    /// One answer per input: the cache's, or `None` while the forward pass owes it.
    answers: Vec<Option<Vec<f32>>>,
    keys: Vec<ResultCacheKey>,
    cache_hits: Vec<usize>,
    key_inputs: Vec<ResultKeyInput>,
    cross_encoder: bool,
}

impl PointwiseFlow {
    /// Whether the missed inputs are scored as (query, document) pairs (one number each) rather than
    /// pooled into vectors. Requests of the two kinds never share a forward pass.
    #[must_use]
    pub(crate) const fn cross_encoder(&self) -> bool {
        self.cross_encoder
    }

    /// The inputs the cache did not answer, in request order: the forward pass's rows.
    #[must_use]
    pub(crate) fn missed<'t>(&self, input_tokens: &'t [Vec<u32>]) -> Vec<&'t [u32]> {
        input_tokens
            .iter()
            .zip(&self.answers)
            .filter(|(_, answer)| answer.is_none())
            .map(|(tokens, _)| tokens.as_slice())
            .collect()
    }
}

/// **The forward pass over `inputs`** (step 8): one call of the encoder's many-input word, pooled
/// vectors or, for a cross-encoder, one score each (cached as a vector of one under the reranking
/// service class, which the key already separates from an embedding of the same tokens).
pub(crate) fn forward_pass<E: EncoderModel>(
    encoder: &mut E,
    cross_encoder: bool,
    inputs: &[&[u32]],
) -> ServingResult<Vec<Vec<f32>>> {
    if cross_encoder {
        Ok(encoder
            .score_many(inputs)?
            .into_iter()
            .map(|score| vec![score])
            .collect())
    } else {
        encoder.encode_and_pool_many(inputs)
    }
}

/// Chapter 38.2, steps 6 to 11. Steps 1 to 5 already happened at the entry, for both flows.
///
/// The trace this records uses `FlowStep` names for the steps the two chapters share — 38.2's
/// "result cache lookup" is 38.1's step 7 and its "finalization" is step 26 — and records nothing
/// for the steps 38.2 says a pure encoder does not have. A reader of the trace can therefore see
/// the absence rather than having to know about it.
///
/// This is one request alone; [`begin_encoder_flow`] and [`finish_encoder_flow`] are its two
/// halves, which [`crate::entry::ServingEntry::finish_next_encode`] runs around one forward pass shared
/// by several requests. A request's answer is the same either way (the encode word answers each
/// input bit for bit as it would alone).
#[allow(clippy::too_many_arguments)]
pub fn run_encoder_flow<E: EncoderModel, C: EmbeddingResultCache>(
    request: &ServingRequest,
    context: &SecurityContext,
    resolved: &ResolvedModel,
    input_tokens: &[Vec<u32>],
    preprocessing: &PreprocessingVersions,
    rerank: &crate::encoder_model::RerankScoring,
    encoder: &mut E,
    results: &mut C,
    trace: &mut ServingTrace,
    timeline: &mut EmissionTimeline,
) -> ServingResult<EncoderOutcome> {
    match begin_encoder_flow(
        request,
        context,
        resolved,
        input_tokens,
        preprocessing,
        rerank,
        encoder,
        results,
        trace,
    )? {
        EncoderFlow::Listwise => {
            let crate::encoder_model::RerankScoring::Listwise(template) = rerank else {
                return Err(ServingRefusal::NotAnEncoderRequest {
                    subject: "a listwise flow without its template",
                });
            };
            run_listwise(
                request,
                resolved,
                input_tokens,
                preprocessing,
                template,
                encoder,
                results,
                trace,
                timeline,
            )
        }
        EncoderFlow::Pointwise(flow) => {
            let missed = flow.missed(input_tokens);
            let vectors = if missed.is_empty() {
                Vec::new()
            } else {
                forward_pass(encoder, flow.cross_encoder(), &missed)?
            };
            finish_encoder_flow(
                flow,
                request,
                input_tokens,
                vectors,
                results,
                trace,
                timeline,
            )
        }
    }
}

/// **Steps 1 to 7 of the encoder flow**: the request's own checks, then every input's fingerprint
/// and cache lookup. Nothing has run on the device when it returns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn begin_encoder_flow<E: EncoderModel, C: EmbeddingResultCache>(
    request: &ServingRequest,
    context: &SecurityContext,
    resolved: &ResolvedModel,
    input_tokens: &[Vec<u32>],
    preprocessing: &PreprocessingVersions,
    rerank: &crate::encoder_model::RerankScoring,
    encoder: &E,
    results: &mut C,
    trace: &mut ServingTrace,
) -> ServingResult<EncoderFlow> {
    let versions = resolved.versions.text()?;
    // Embedding and reranking only, named rather than inferred from `is_autoregressive`: a tensor
    // graph is not autoregressive either, and it has no tokens, cache key or encoder pass here.
    match request.service() {
        ServiceClass::Embedding | ServiceClass::Reranking => {}
        ServiceClass::Generation => {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "a decode loop",
            });
        }
        ServiceClass::TensorGraph => {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "a tensor graph",
            });
        }
    }
    if request.inputs().is_empty() || input_tokens.is_empty() {
        return Err(ServingRefusal::RequestFieldMissing { field: "input" });
    }
    // Step 3's pin, checked against what the encoder is serving right now. A request answered by a
    // model version other than the one it pinned is answered by neither.
    versions.still_current(&encoder.current_versions()?)?;
    // The ownership half of step 2, for the encoder path: the model is resolved against its own
    // owning tenant, exactly as `AcceptedRequest::accept` does it on the generation path.
    context
        .resolve(resolved.owner, tenta_security::ResourceClass::Model)
        .map_err(ServingRefusal::Authorization)?;

    let cross_encoder = request.service() == ServiceClass::Reranking
        && matches!(rerank, crate::encoder_model::RerankScoring::CrossEncoder(_));
    if request.dimensions().is_some() && request.service() != ServiceClass::Embedding {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "dimensions",
            expected: "absent outside an embedding request",
        });
    }
    if let (ServiceClass::Reranking, crate::encoder_model::RerankScoring::Listwise(_)) =
        (request.service(), rerank)
    {
        return Ok(EncoderFlow::Listwise);
    }
    let selection = cross_encoder.then(|| encoder.score_selection());
    let mut cache_hits = Vec::new();
    let mut key_inputs = ResultKeyInput::ORDER.to_vec();

    // Steps 5 and 6 for every input first; the inputs the cache did not answer then go through one
    // forward pass (varlen, TF-P02-079 step 5), alone or beside other requests' (TF-P02-105).
    let mut answers: Vec<Option<Vec<f32>>> = Vec::with_capacity(input_tokens.len());
    let mut keys = Vec::with_capacity(input_tokens.len());
    for (index, tokens) in input_tokens.iter().enumerate() {
        // One key per input, over that input's own tokens. Two inputs of one request are two cache
        // entries, because they are two answers.
        // Step 5 of chapter 38.2: the fingerprint. It is the result-cache key, built from the
        // preprocessing and embedding inputs and nothing else, and chapter 38.1 numbers the same
        // step 6 — so the trace uses that name and one vocabulary covers both flows.
        trace.entered(FlowStep::Fingerprint);
        let key = ResultCacheKey::of(
            request.service(),
            resolved,
            preprocessing,
            selection.as_deref(),
            tokens,
        )?;
        key_inputs = key.inputs().to_vec();

        // Step 6: the result-cache lookup. Chapter 38.1 numbers the same step 7, and the trace uses
        // that name so one trace vocabulary covers both flows.
        trace.entered(FlowStep::CacheLookup);
        if let Some(hit) = results.lookup(key.digest()) {
            cache_hits.push(index);
            answers.push(Some(hit));
        } else {
            answers.push(None);
        }
        keys.push(key);
    }
    if answers.iter().any(Option::is_none) {
        // Step 7: admission and reservation of activations only. There is deliberately no call
        // here — no flow is opened, so no `ReservationSet` is completed and no state budget is
        // taken. The step is recorded because it happened: the decision was "activations only".
        trace.entered(FlowStep::Admit);
        trace.entered(FlowStep::Reserve);
    }
    Ok(EncoderFlow::Pointwise(PointwiseFlow {
        answers,
        keys,
        cache_hits,
        key_inputs,
        cross_encoder,
    }))
}

/// **Steps 8 (the answers' publication) to 11**, over the vectors the forward pass answered for
/// [`PointwiseFlow::missed`], in order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_encoder_flow<C: EmbeddingResultCache>(
    flow: PointwiseFlow,
    request: &ServingRequest,
    input_tokens: &[Vec<u32>],
    vectors: Vec<Vec<f32>>,
    results: &mut C,
    trace: &mut ServingTrace,
    timeline: &mut EmissionTimeline,
) -> ServingResult<EncoderOutcome> {
    let PointwiseFlow {
        mut answers,
        keys,
        cache_hits,
        key_inputs,
        cross_encoder,
    } = flow;
    let missed = answers.iter().filter(|answer| answer.is_none()).count();
    if vectors.len() != missed {
        return Err(ServingRefusal::ExecutorRefused {
            subject: "a non-generating forward pass",
            reason: format!("the encoder answered {} of {missed} inputs", vectors.len()),
        });
    }
    for ((answer, key), vector) in answers
        .iter_mut()
        .zip(&keys)
        .filter(|(answer, _)| answer.is_none())
        .zip(vectors)
    {
        results.publish(key.digest(), &vector);
        *answer = Some(vector);
    }
    let mut pooled = Vec::with_capacity(input_tokens.len());
    pooled.extend(answers.into_iter().flatten());

    // Step 9: pooling and scoring. Pooling happened in the encoder; scoring is here, because a
    // score is a relation between two of its answers and the encoder answers about one input.
    let scores = match request.service() {
        ServiceClass::Reranking if cross_encoder => {
            let scores = pooled
                .iter()
                .map(|answer| answer.first().copied())
                .collect::<Option<Vec<f32>>>()
                .ok_or(ServingRefusal::ExecutorRefused {
                    subject: "cross-encoder scoring",
                    reason: "an answer carried no score".to_owned(),
                })?;
            // The pairs' own answers are the scores; there is no pooled vector to hand back.
            pooled.clear();
            scores
        }
        ServiceClass::Reranking => score_against_query(&pooled),
        ServiceClass::Embedding => {
            // Matryoshka truncation after the cache, so one cached vector answers every width.
            if let Some(dimensions) = request.dimensions() {
                for vector in &mut pooled {
                    *vector = crate::encoder_model::truncate_normalized(vector, dimensions)?;
                }
            }
            Vec::new()
        }
        ServiceClass::Generation => {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "a decode loop",
            });
        }
        ServiceClass::TensorGraph => {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "a tensor graph",
            });
        }
    };

    // Step 10: the emission. It is recorded on the timeline so the span from the entry to the
    // result exists as a number — and it is *not* stamped with the generation flow's measurement
    // point. Corrected 2026-08-25: the comment here used to claim that a TTFT taken on an embedding
    // request and one taken on a generation request "mean the same thing", and they do not. The
    // point of 38.1 is defined against the commit that released a text fragment and against the
    // interval to the next one; this flow commits nothing, releases no text fragment, and has no
    // next one. See `EncoderAnswer::measurement_point`.
    trace.entered(FlowStep::DetokenizeAndEmit);
    let sequence = OutputSequence::new(1).map_err(ServingRefusal::Flow)?;
    timeline.emitted(sequence, Instant::now());

    // Step 11.
    trace.entered(FlowStep::Finalize);

    Ok(EncoderOutcome {
        service: request.service(),
        pooled,
        scores,
        cache_hits,
        prompt_tokens: input_tokens.iter().map(Vec::len).sum(),
        key_inputs,
    })
}

/// **A listwise reranker's steps 5 to 11** (jina-reranker-v3, TF-P02-079 slice 4): one prompt
/// holds every document and the query; its markers are found in its tokens, the encoder answers one
/// score per document, and the scores are cached under one key over the prompt's tokens and the
/// two marker ids.
#[allow(clippy::too_many_arguments)]
fn run_listwise<E: EncoderModel, C: EmbeddingResultCache>(
    request: &ServingRequest,
    resolved: &ResolvedModel,
    input_tokens: &[Vec<u32>],
    preprocessing: &PreprocessingVersions,
    template: &crate::encoder_model::ListwiseTemplate,
    encoder: &mut E,
    results: &mut C,
    trace: &mut ServingTrace,
    timeline: &mut EmissionTimeline,
) -> ServingResult<EncoderOutcome> {
    let [prompt] = input_tokens else {
        return Err(ServingRefusal::ExecutorRefused {
            subject: "listwise reranking",
            reason: format!(
                "{} prompts where one holds every document",
                input_tokens.len()
            ),
        });
    };
    let documents = request.inputs().len().saturating_sub(1);
    let markers = template.markers(prompt, documents)?;
    // The encoder reads the prompt cut after each marker, so the work is the sum of those cuts;
    // it is bounded like any request's tokens.
    let work = markers
        .iter()
        .fold(0_usize, |total, marker| total.saturating_add(marker + 1));
    if work > crate::encoder_model::ENCODER_MAX_REQUEST_TOKENS {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field: "documents",
            value: work as f64,
            lowest: 1.0,
            highest: crate::encoder_model::ENCODER_MAX_REQUEST_TOKENS as f64,
        });
    }
    trace.entered(FlowStep::Fingerprint);
    let selection = template.marker_ids();
    let key = ResultCacheKey::of(
        request.service(),
        resolved,
        preprocessing,
        Some(&selection),
        prompt,
    )?;
    trace.entered(FlowStep::CacheLookup);
    let (scores, cache_hits) = if let Some(hit) = results.lookup(key.digest()) {
        (hit, vec![0])
    } else {
        trace.entered(FlowStep::Admit);
        trace.entered(FlowStep::Reserve);
        let scores = encoder.score_listwise(prompt, &markers)?;
        if scores.len() != documents {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "listwise reranking",
                reason: format!("{} scores for {documents} documents", scores.len()),
            });
        }
        results.publish(key.digest(), &scores);
        (scores, Vec::new())
    };
    trace.entered(FlowStep::DetokenizeAndEmit);
    let sequence = OutputSequence::new(1).map_err(ServingRefusal::Flow)?;
    timeline.emitted(sequence, Instant::now());
    trace.entered(FlowStep::Finalize);
    Ok(EncoderOutcome {
        service: request.service(),
        pooled: Vec::new(),
        scores,
        cache_hits,
        prompt_tokens: prompt.len(),
        key_inputs: key.inputs().to_vec(),
    })
}

/// The reranking score of every document against the first input, which is the query.
///
/// Cosine similarity, computed here rather than in the encoder because it is a relation between two
/// of the encoder's answers. A query with no documents scores nothing, which is an empty list and
/// not a zero.
fn score_against_query(pooled: &[Vec<f32>]) -> Vec<f32> {
    let Some((query, documents)) = pooled.split_first() else {
        return Vec::new();
    };
    documents
        .iter()
        .map(|document| cosine(query, document))
        .collect()
}

/// Cosine similarity, answering zero for a pair with no shared dimensions or a zero-length vector.
///
/// Zero rather than `NaN`: a `NaN` score sorts unpredictably and would silently reorder results.
fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut left_norm = 0.0_f32;
    let mut right_norm = 0.0_f32;
    for (a, b) in left.iter().zip(right.iter()) {
        dot += a * b;
        left_norm += a * a;
        right_norm += b * b;
    }
    let scale = left_norm.sqrt() * right_norm.sqrt();
    if scale == 0.0 || !scale.is_finite() {
        return 0.0;
    }
    dot / scale
}
