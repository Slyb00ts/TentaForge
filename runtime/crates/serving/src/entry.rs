// =============================================================================
// File: entry.rs
// Description: The one public entry of the serving core: chapter 38.1 from acceptance to
//              finalization, entered identically by HTTP and by the CLI.
// Example: let answer = entry.serve(request, &ports, &mut runtime)?;
// =============================================================================

//! `ADR-0004` point 1: "the measured path in P02 is one public entry of `tenta-serving` realising
//! the full `ARCH-REQUEST-FLOW`, called by the same code regardless of whether the request came in
//! over HTTP or through `runtime/tools/tenta`; every measurement that does not come in through this
//! entry is diagnostic."
//!
//! [`ServingEntry::serve`] is that entry. There is exactly one of it, it takes exactly one request
//! type, and the HTTP reader's whole job is to build one of those. `http_and_cli_share_one_path`
//! compares the step traces of both entrances and the answers of both.
//!
//! ## Where the seams are, named rather than hidden
//!
//! **Steps 4 and 5 are ports.** `tenta-request-runtime` marks them `FlowScope::CallerSupplied` and
//! refuses to record them, because that crate performs neither. This crate is the caller that
//! performs them, and it performs them by calling a [`crate::ports::ChatTemplateRenderer`] and a
//! [`crate::ports::PromptEncoder`] — refusing when neither is installed, never substituting.
//!
//! **Steps 15 to 23 are the entry's own loop, and step 21 is inside it.** The chapter puts the
//! emission between the commit at step 20 and the repeat at step 23, so this entry drives
//! `RequestFlow::decode_once` and `RequestFlow::stream_outbox` one iteration at a time rather than
//! calling `run_to_stop` and dispatching the whole outbox afterwards.
//!
//! It used to do the latter, and the cost was not a rounding error. `TF-P02-038` §9.6 measured what
//! it did to the numbers: all of a request's fragments were handed over inside the closing flush,
//! microseconds apart, so `TimeToFirstToken` was the wall clock of the *whole* request and every
//! inter-token interval was a fraction of a microsecond. The stamps were honest; the handover was
//! not where the chapter puts it. `emissions_are_stamped_as_the_loop_releases_them` is the test that
//! the loop, and not the flush, is what a stamp now measures.

use crate::auth::AuthenticationGate;
use crate::config::{ConfigKey, ConfigValueSnapshot, ServingConfiguration};
use crate::encode::{EncoderOutcome, PreprocessingVersions};
use crate::error::{ServingRefusal, ServingResult};
use crate::graph_charges::TransientCharge;
use crate::measure::{EmissionTimeline, HostOverheadLedger, SERVING_EMISSION_POINT};
use crate::ports::{
    EmbeddingResultCache, EncoderModel, FlowPlan, FlowRuntime, GraphModel, InstalledPorts,
    PromptText,
};
use crate::quota::{AdmissionHold, TenantGovernor};
use crate::reasoning::{AnswerSplitter, ReasoningSpan, SplitAnswer};
use crate::request::{ServiceClass, ServingRequest, ServingTrace};
use crate::tensor_frame::{FrameTensor, TensorFrame};
use crate::transport::{MeasuringTransport, SplittingTransport};
use std::time::{Duration, Instant};
use tenta_core_types::{PhysicalDeviceId, RequestId, SecureClock, StepDurabilityClass};
use tenta_executor::slot::RequestSlotId;
use tenta_request_runtime::detokenize::StopReason;
use tenta_request_runtime::dispatch::OutputTransport;
use tenta_request_runtime::flow::RequestFlow;
use tenta_request_runtime::intake::{AcceptedRequest, GenerationParameters};
use tenta_request_runtime::step::FlowStep;
use tenta_security::{AuditSink, AuthorizedOperationKind, SecurityContext};
use tenta_telemetry::HostOverheadPart;
use tenta_tensor_processors::{IMAGE_LIMITS, ImageHeader, ImageInput, InputRefusal};

/// What one served request produced.
#[derive(Clone, Debug)]
pub struct ServingAnswer {
    request: RequestId,
    /// **The seat this run stood on**, as the driver placed it.
    ///
    /// On the answer because a probe reading a transcript has no other way to tell which region a
    /// request used: a pool that takes an idle seat back logs the seat it emptied, and without this
    /// number "a seat was emptied" cannot be told from "the seat this very request opened on gave
    /// its old region back". A critic showed a probe passing on exactly that confusion.
    slot: RequestSlotId,
    text: String,
    /// The part of the answer that was the model's thinking rather than its reply.
    ///
    /// Empty for every run of a deployment that declared no reasoning span, and for every run whose
    /// prompt did not open one — which is what makes [`Self::text`] mean exactly what it meant
    /// before this field existed.
    ///
    /// It is computed from [`Self::text`]'s own bytes rather than accumulated from the transport,
    /// deliberately: a delivery the transport could not place — a client that stopped reading — is
    /// still text the model produced and still belongs in the answer this entry returns. Both
    /// divisions apply the same rule to the same characters, so the stream and the single body
    /// agree without one being derived from the other.
    reasoning: String,
    /// The answer's pieces as they were emitted, a token's text each, until [`ServingEntry::divide_answer`] divides them.
    pieces: Vec<String>,
    /// Whatever the streaming splitter was still holding when the run ended.
    ///
    /// A run cut off inside a partial closing marker leaves text that no sequence carried. It is in
    /// [`Self::reasoning`] like the rest of the thinking; this field is what a *stream* puts in its
    /// closing frame, because that text never had a fragment of its own to ride on.
    reasoning_tail: String,
    /// The function calls found in the reply when the request declared functions; the reply text
    /// above is then what is left outside them.
    tool_calls: Vec<crate::tool_calls::ParsedToolCall>,
    /// How many of them no fragment carried, because only the answer's end said that they are calls
    /// (the thought they end was never closed).
    calls_in_tail: usize,
    /// Reply text a stream was still holding when the run ended (a call cut off half way), which
    /// its closing frame carries because no fragment did.
    content_tail: String,
    prompt_tokens: usize,
    /// How many prompt tokens this request did **not** prefill, because the seat already held them.
    ///
    /// `ADR-0009`. Zero is the ordinary answer and the answer of every stack that keeps no seat
    /// residency. It is on the answer because a run that skipped work has to be able to say so:
    /// a number in a benchmark that moved for a reason nobody can name is the shape of defect this
    /// tree keeps paying for, and "the seat was warm" is the reason.
    reused_prefix_tokens: usize,
    /// How many prompt tokens this request's prefill chunks actually wrote, counted by the entry as
    /// the chunks land: the prompt less what an attached prefix or a warm seat already held. The
    /// numerator of a prompt rate over [`Self::prefill_wall`], so a pass that reused a prefix is a
    /// rate over the work it did and a cold pass a rate over the whole prompt.
    prefilled_tokens: usize,
    generated_tokens: usize,
    /// The token identifiers this request committed, in order.
    ///
    /// The answer's text is what a client reads; these are what a *frozen control* compares. The
    /// binary's `run` command has printed `next_token=` and `produced=` since P01, and those are
    /// token identifiers — so an entry that answered only in text would have made the three frozen
    /// answers uncheckable through it, which is the opposite of what wiring the binary in is for.
    ///
    /// They come from `RequestFlow::generated`, which is the committed prefix, not from what step
    /// 19 selected: a token step 19 chose and no commit carried is not in this list.
    tokens: Vec<u32>,
    commits: usize,
    trace: ServingTrace,
    timeline: EmissionTimeline,
    overhead: HostOverheadLedger,
    configuration: Vec<ConfigValueSnapshot>,
    /// The measurement point every number in [`Self::timeline`] was taken against.
    measurement_point: &'static str,
    /// The seed this request's tokens were drawn by, its own where it named none; `None` for an answer that drew nothing.
    seed: Option<u64>,
    /// What speculation did for this request, set by the composition root that owns the runtime
    /// once the answer is out of the driver (`None` when it did not say).
    speculation: Option<crate::execute::RequestSpeculation>,
    /// The named reason the shared key and value pool ended this request early, when it did. The
    /// finish reason is `length` either way ([`Self::stop_reason`]).
    capacity_stop: Option<String>,
    /// Why the run stopped, as the core recorded it.
    ///
    /// **Added 2026-08-26 because the answer already knew and was not saying.** The detokenizer
    /// this answer reads its text's end off has held a
    /// [`StopReason`] since round six — the model's end-of-sequence token, a configured stop
    /// token, a stop string, the token budget, the time budget or a cancellation — and every one of
    /// them is written by `RequestFlow::decode_step`. Nothing carried it out of the entry, so a
    /// transport had to *infer* whether the answer it was writing was complete, and the only thing
    /// it could infer from was `generated_tokens == max_tokens` — a second encoding, in a writer,
    /// of a rule the flow owns.
    ///
    /// `None` means the run ended without the flow recording a reason. It is not "it finished
    /// normally": a caller that needs the difference between "the model stopped" and "nobody wrote
    /// down why" gets it, rather than being handed a default that reads like the former.
    stop_reason: Option<StopReason>,
    /// The wall clock of steps 4 and 5: the prompt's tokenization, measured by the entry.
    ///
    /// **A third span, added 2026-09-14 because `TF-P02-029`'s point 110 asks whether the host's
    /// tokenizer is a bottleneck and the entry had no seam from which to answer it.** The two spans
    /// below both begin at the prefill; everything before it — the template render, the
    /// tokenization, the admission — was inside [`Self::entry_wall`] and in no phase of its own.
    /// Timed around `PromptEncoder::encode` in each arm of the service match, so in the generation
    /// arm it is the tokenization and not the render that stands before it.
    ///
    /// The tokens it produced are [`Self::prompt_tokens`], so the two together are one throughput —
    /// the prompt's tokenization rate, which
    /// [`crate::measure::ServingQuantity::TokenizationTokensPerSecond`] reads off this pair.
    tokenize_wall: Duration,
    /// The wall clock of steps 11 and 12: the prompt's prefill, measured by the entry.
    ///
    /// One of the two spans `ADR-0003` requires a trial to report separately. Timed around
    /// `RequestFlow::prefill`, so it ends at the commit of the last prompt chunk and carries no
    /// part of the continuation.
    prefill_wall: Duration,
    /// The wall clock of steps 15 to 23: the token continuation, measured by the entry.
    ///
    /// The other of the two, and the denominator of the gate's primary metric. Timed around the
    /// entry's own decode loop, which is the whole of steps 15 to 23 and nothing before it — the
    /// prefill has already committed when this clock starts.
    ///
    /// **It includes the emission, since 2026-08-25, because step 21 is inside the loop.** Before
    /// that the outbox was dispatched after this clock had been read, so the span excluded the one
    /// step of the chapter that hands the client its text. The span is now what the chapter says it
    /// is; the consequence for the gate's denominator is recorded in this card's evidence rather
    /// than left to be noticed in a diff of two matrices.
    generation_wall: Duration,
    /// The hardware that executed this request's steps, where the runtime under the entry attested
    /// one.
    ///
    /// `None` is the honest answer from a stack with nothing under it, and it is what stops a run
    /// with no device from obtaining the production measured path: see
    /// [`crate::measure::ServingCell::reduce`]. It is read off the runtime after the decode loop,
    /// so it names the device that ran the steps rather than one a composition root announced
    /// before anything ran.
    ///
    /// It is a `PhysicalDeviceId` and not the `DeviceAttestation` it came from, deliberately: the
    /// identity is what a report prints, and the attestation is what
    /// [`crate::ports::FlowRuntime::attested_device`] would accept back from a runtime that ran
    /// nothing.
    executing_device: Option<PhysicalDeviceId>,
    /// How long the entry itself took, from before step 1 to the answer.
    ///
    /// Timed inside [`ServingEntry::serve`] rather than by whoever called it. `ADR-0004` point 1
    /// makes this entry the measured path, so the wall clock of that path is the entry's own
    /// number — a harness that timed the call itself would be attaching a production-path label to
    /// a number the entry never saw. [`crate::measure::ServingCell`] reads it off this answer, and
    /// after `TF-P02-024` round 5 that is the only public way a production-path cell is built.
    entry_wall: Duration,
}

impl ServingAnswer {
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    /// The seat this run stood on. See the field.
    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The model's thinking, when a declared reasoning span divided this answer.
    ///
    /// Empty is the ordinary answer and means there was nothing to divide — not that the model
    /// thought about nothing.
    #[must_use]
    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    /// The thinking that no output sequence carried, for a stream's closing frame.
    #[must_use]
    pub fn reasoning_tail(&self) -> &str {
        &self.reasoning_tail
    }

    /// The function calls the model made, empty when the request declared none or the model made
    /// none.
    #[must_use]
    pub fn tool_calls(&self) -> &[crate::tool_calls::ParsedToolCall] {
        &self.tool_calls
    }

    /// How many of [`Self::tool_calls`], the last ones, no output sequence carried: a stream sends them before its closing
    /// frame.
    #[must_use]
    pub const fn calls_in_tail(&self) -> usize {
        self.calls_in_tail
    }

    /// Reply text held back by the tool-call filter at the end of the run.
    #[must_use]
    pub fn content_tail(&self) -> &str {
        &self.content_tail
    }

    /// Whether a reasoning span divided this answer.
    #[must_use]
    pub fn has_reasoning(&self) -> bool {
        !self.reasoning.is_empty()
    }

    /// What speculation did for this request, when the composition root recorded it.
    #[must_use]
    pub const fn speculation(&self) -> Option<crate::execute::RequestSpeculation> {
        self.speculation
    }

    /// Why the shared key and value pool ended this request early with `length`, or `None`.
    #[must_use]
    pub fn capacity_stop(&self) -> Option<&str> {
        self.capacity_stop.as_deref()
    }

    /// Records what speculation did for this request, before the answer is written.
    pub fn set_speculation(&mut self, speculation: Option<crate::execute::RequestSpeculation>) {
        self.speculation = speculation;
    }

    /// Why the run stopped, if the flow recorded a reason.
    ///
    /// The six conditions of chapter 21.1 are one enum in `tenta-request-runtime` and this hands
    /// that value on unchanged. A caller that has to answer "is this text complete?" — every
    /// transport that speaks a wire format with a completion field — asks here instead of
    /// reconstructing the answer from the token counts.
    #[must_use]
    pub const fn stop_reason(&self) -> Option<&StopReason> {
        self.stop_reason.as_ref()
    }

    /// How many prompt tokens the seat already held, so this request never prefilled them.
    #[must_use]
    pub const fn reused_prefix_tokens(&self) -> usize {
        self.reused_prefix_tokens
    }

    /// How many prompt tokens this request's prefill chunks wrote. See the field.
    #[must_use]
    pub const fn prefilled_tokens(&self) -> usize {
        self.prefilled_tokens
    }

    #[must_use]
    pub const fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    #[must_use]
    pub const fn generated_tokens(&self) -> usize {
        self.generated_tokens
    }

    /// **The seed the answer's tokens were drawn by**: the client's, or the request's own where it named none. The same
    /// request with this seed has the same answer where nothing was drafted; which drafts are accepted at a temperature
    /// depends on the load. `None` for a greedy answer.
    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// The token identifiers this request committed, in order.
    #[must_use]
    pub fn committed_tokens(&self) -> &[u32] {
        &self.tokens
    }

    #[must_use]
    pub const fn commits(&self) -> usize {
        self.commits
    }

    #[must_use]
    pub const fn trace(&self) -> &ServingTrace {
        &self.trace
    }

    #[must_use]
    pub const fn timeline(&self) -> &EmissionTimeline {
        &self.timeline
    }

    #[must_use]
    pub const fn host_overhead(&self) -> &HostOverheadLedger {
        &self.overhead
    }

    /// Every configuration value this request resolved, with its level, priority and status.
    #[must_use]
    pub fn configuration(&self) -> &[ConfigValueSnapshot] {
        &self.configuration
    }

    #[must_use]
    pub const fn measurement_point(&self) -> &'static str {
        self.measurement_point
    }

    /// How long the entry took on this request, measured by the entry.
    #[must_use]
    pub const fn entry_wall(&self) -> Duration {
        self.entry_wall
    }

    /// The wall clock of the prompt's prefill, measured by the entry: **what the client waited**,
    /// from the first prompt chunk to the commit of the last. The first chunk's span opens before
    /// the chunk reaches the device, also where a batched prefill call runs it ahead of the seat's
    /// own prefill ([`InFlightGeneration::open_prefill_span`]). When the concurrent driver writes a
    /// prompt in slices, the decode rounds and other seats' slices between them are inside it, so
    /// prompt tokens over this span is a client-wait rate under load, not the device's prefill
    /// speed; alone (one slice) the two coincide.
    #[must_use]
    pub const fn prefill_wall(&self) -> Duration {
        self.prefill_wall
    }

    /// The wall clock of the prompt's tokenization, measured by the entry.
    ///
    /// With [`Self::prompt_tokens`] as its numerator this is the tokenization rate — the other half
    /// of point 110's comparison, and a span no phase of `ADR-0003`'s trial covers.
    #[must_use]
    pub const fn tokenize_wall(&self) -> Duration {
        self.tokenize_wall
    }

    /// The wall clock of the token continuation, measured by the entry.
    #[must_use]
    pub const fn generation_wall(&self) -> Duration {
        self.generation_wall
    }

    /// The hardware this request's steps ran on, where the runtime attested one.
    #[must_use]
    pub const fn executing_device(&self) -> Option<PhysicalDeviceId> {
        self.executing_device
    }
}

/// What one served encoder request produced.
#[derive(Clone, Debug)]
pub struct EncoderAnswer {
    request: RequestId,
    outcome: EncoderOutcome,
    trace: ServingTrace,
    timeline: EmissionTimeline,
    /// `None`, and the reason is the point of the field being an `Option`. See
    /// [`Self::measurement_point`].
    measurement_point: Option<&'static str>,
}

impl EncoderAnswer {
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn outcome(&self) -> &EncoderOutcome {
        &self.outcome
    }

    #[must_use]
    pub const fn trace(&self) -> &ServingTrace {
        &self.trace
    }

    #[must_use]
    pub const fn timeline(&self) -> &EmissionTimeline {
        &self.timeline
    }

    /// The identifier of the instant this flow's number was taken against, where one is defined.
    ///
    /// **It is `None`, since 2026-08-25, and that is a refusal and not an omission.** Until that
    /// date this answer carried [`crate::measure::SERVING_EMISSION_POINT`] —
    /// `serving-emission-after-commit-v1` — which is the point derived for chapter 38.1 from
    /// `ARCH-STEP-COMMIT`'s rule that emission follows the commit that produced the fragment. It
    /// names two things at once: the instant TTFT is taken at, and the instant between which two
    /// inter-token intervals are counted. Chapter 38.2 has neither. It has no commit, no state
    /// publication and no autoregressive prefill ("the handoff, decode, speculation and state
    /// publication steps do not occur"), it produces a pooled vector or a score rather than a text fragment,
    /// and having no continuation it has no second emission and therefore no interval at all.
    ///
    /// So the identifier meant one thing on one flow and something else on the other, which is
    /// precisely the defect a measurement point exists to prevent: two numbers under one name that
    /// cannot be compared. The honest answer available to code is to stop claiming the point, and
    /// that is what this is. Minting a second identifier for 38.2 — and a third for 38.3, whose
    /// artifact stream carries the same `OutputSequence` discipline — is a decision about the
    /// measurement protocol and is not made in this file; the `Option` is where it lands when it is
    /// made.
    #[must_use]
    pub const fn measurement_point(&self) -> Option<&'static str> {
        self.measurement_point
    }
}

/// What one served tensor-graph request produced (ADR-0047 §3, S4c2c D4).
///
/// The outputs are owned copies of exactly the extents and bytes an `OK` run wrote; a refused or
/// faulty destination is never here. Serialising them as a `TFTRFRM1` answer is the S4d route's.
///
/// **Not `Clone`** (S4d): its reservation funds exactly one copy of the outputs, so a clone would
/// be memory the account does not see.
#[derive(Debug)]
pub struct TensorGraphAnswer {
    request: RequestId,
    outputs: Vec<crate::graph::HostTensor>,
    alignment_copies: usize,
    run_wall: Duration,
    /// How many requests of the graph the plugin call that ran this one carried (one when it ran alone).
    run_width: usize,
    entry_wall: Duration,
    configuration: Vec<ConfigValueSnapshot>,
    trace: ServingTrace,
    /// A task route's processed answer (S4d step 4): the detections, mapped back to the uploaded
    /// image, and the processor times. `None` for a raw `/v1/tensors` answer and for a detection
    /// whose output half has not run ([`Self::complete`]); when set, `outputs` is empty — the raw
    /// outputs were read by the profile's output half and dropped.
    detection: Option<Box<Detected>>,
    /// A detection run and settled whose output half is still to run, on whichever thread writes
    /// the answer ([`Self::complete`]): the loop that owns the graph does not spend its time on it.
    pending: Option<Box<PendingDetection>>,
    /// The raw run's reservation while the outputs are held for the output half.
    raw_funding: Option<TransientCharge>,
    /// The graph's list the raw outputs' storage goes back to once the output half has read them ([`Self::complete`]).
    kept: Option<std::sync::Arc<crate::graph::KeptOutputs>>,
    /// The run's reservation for the output bytes (S4d), declared last so it is given back after
    /// the outputs are dropped. For a detection, the output half's reservation, which funds the
    /// detections.
    funding: TransientCharge,
}

/// What a detection needs to turn its raw outputs into its answer.
#[derive(Debug)]
struct PendingDetection {
    profile: &'static tenta_tensor_processors::Profile,
    thresholds: tenta_tensor_processors::Thresholds,
    geometry: tenta_tensor_processors::Geometry,
    format: tenta_tensor_processors::ImageFormat,
    width: u32,
    height: u32,
    orientation: u8,
    decode_wall: Duration,
    preprocess_wall: Duration,
}

/// **What `/v1/vision/detect` answers** (S4d step 4): the profile's detections in the uploaded
/// image's upright pixels, what the image was, and the time of each stage around the raw run.
#[derive(Debug)]
pub struct Detected {
    profile: &'static tenta_tensor_processors::Profile,
    format: tenta_tensor_processors::ImageFormat,
    width: u32,
    height: u32,
    orientation: u8,
    answer: tenta_tensor_processors::Answer,
    decode_wall: Duration,
    preprocess_wall: Duration,
    postprocess_wall: Duration,
}

impl Detected {
    /// The processor profile that prepared and answered the run.
    #[must_use]
    pub const fn profile(&self) -> &'static tenta_tensor_processors::Profile {
        self.profile
    }

    /// The uploaded file's format.
    #[must_use]
    pub const fn format(&self) -> tenta_tensor_processors::ImageFormat {
        self.format
    }

    /// The upright image's width and height, the space every coordinate is in.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The EXIF orientation that was applied, 1 when none.
    #[must_use]
    pub const fn orientation(&self) -> u8 {
        self.orientation
    }

    /// The detections, the candidates before NMS, the cap's cut and the thresholds used.
    #[must_use]
    pub const fn answer(&self) -> &tenta_tensor_processors::Answer {
        &self.answer
    }

    /// The file's decode, with its orientation.
    #[must_use]
    pub const fn decode_wall(&self) -> Duration {
        self.decode_wall
    }

    /// The profile's input half and the input frame's construction.
    #[must_use]
    pub const fn preprocess_wall(&self) -> Duration {
        self.preprocess_wall
    }

    /// The profile's output half: decoder, NMS and the back-map.
    #[must_use]
    pub const fn postprocess_wall(&self) -> Duration {
        self.postprocess_wall
    }
}

impl TensorGraphAnswer {
    /// **Runs a detection's output half** (the profile's decode, threshold and NMS over the raw
    /// outputs) on the calling thread, gives the raw outputs' storage back to its graph's list for the next run
    /// ([`crate::graph::KeptOutputs`]), then their reservation, and leaves the
    /// answer a task route writes. The request was settled when it was run, so a refusal here
    /// leaves it counted, as any refusal after the run does. An answer that is not a pending
    /// detection is returned as it is.
    ///
    /// # Errors
    /// The profile's refusal of the outputs.
    pub fn complete(mut self) -> ServingResult<Self> {
        let Some(pending) = self.pending.take() else {
            return Ok(self);
        };
        let started = Instant::now();
        let outputs: Vec<&[u8]> = self
            .outputs
            .iter()
            .map(|tensor| tensor.bytes.as_slice())
            .collect();
        let answer = pending
            .profile
            .answer(&outputs, &pending.geometry, pending.thresholds);
        drop(outputs);
        // the raw outputs are read: their storage goes back to the graph's list for its next run, before their reservation
        let raw = std::mem::take(&mut self.outputs);
        match self.kept.take() {
            Some(kept) => raw
                .into_iter()
                .for_each(|tensor| kept.give_back(tensor.bytes)),
            None => drop(raw),
        }
        self.raw_funding = None;
        let answer = answer.map_err(|refusal| ServingRefusal::Processor {
            rule: refusal.rule(),
        })?;
        self.detection = Some(Box::new(Detected {
            profile: pending.profile,
            format: pending.format,
            width: pending.width,
            height: pending.height,
            orientation: pending.orientation,
            answer,
            decode_wall: pending.decode_wall,
            preprocess_wall: pending.preprocess_wall,
            postprocess_wall: started.elapsed(),
        }));
        Ok(self)
    }

    /// The processed answer of a task route, if this is one.
    #[must_use]
    pub fn detection(&self) -> Option<&Detected> {
        self.detection.as_deref()
    }

    /// The bytes the answer's reservation funds now: its outputs' bytes, extents and entries.
    #[must_use]
    pub fn funded_bytes(&self) -> u64 {
        self.funding.bytes()
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    /// The outputs, in port order.
    #[must_use]
    pub fn outputs(&self) -> &[crate::graph::HostTensor] {
        &self.outputs
    }

    /// How many inputs the run copied for alignment; zero for an 8-aligned frame body.
    #[must_use]
    pub const fn alignment_copies(&self) -> usize {
        self.alignment_copies
    }

    /// The raw graph run alone (ADR-0003's tensor amendment excludes processors from it).
    #[must_use]
    pub const fn run_wall(&self) -> Duration {
        self.run_wall
    }

    /// How many requests the plugin call that ran this request carried (one when it ran alone).
    #[must_use]
    pub const fn run_width(&self) -> usize {
        self.run_width
    }

    /// The entry, from step 1 to the answer.
    #[must_use]
    pub const fn entry_wall(&self) -> Duration {
        self.entry_wall
    }

    /// The deployment and model configuration this request was answered under.
    #[must_use]
    pub fn configuration(&self) -> &[ConfigValueSnapshot] {
        &self.configuration
    }

    #[must_use]
    pub const fn trace(&self) -> &ServingTrace {
        &self.trace
    }

    /// **This answer as one canonical frame named `model`** (S4d E3): the outputs in port order,
    /// each with the extents and bytes the run wrote, borrowed from this answer. Nothing is
    /// copied; [`crate::tensor_frame::TensorFrame::write_after`] writes it.
    ///
    /// # Errors
    /// More outputs than a frame carries, a rank past eight or a frame past the transport bound:
    /// the host's fault (`GraphRunFault`), never the client's.
    pub fn as_frame<'a>(
        &'a self,
        model: &'a str,
    ) -> ServingResult<crate::tensor_frame::TensorFrame<'a>> {
        const NONE: crate::tensor_frame::FrameTensor<'static> = crate::tensor_frame::FrameTensor {
            port: 0,
            dtype: 0,
            rank: 0,
            shape: [0; 8],
            bytes: &[],
        };
        let mut views = [NONE; crate::tensor_frame::MAX_TENSORS];
        if self.outputs.len() > views.len() {
            return Err(ServingRefusal::GraphRunFault {
                subject: "an answer with more tensors than a frame carries",
            });
        }
        for (port, (view, output)) in views.iter_mut().zip(&self.outputs).enumerate() {
            *view = output.view(port as u32);
        }
        crate::tensor_frame::TensorFrame::from_parts(
            model,
            views.get(..self.outputs.len()).unwrap_or_default(),
        )
        .map_err(|_| ServingRefusal::GraphRunFault {
            subject: "the answer frame",
        })
    }
}

/// Every flow's answer. One return type, because one entry. Not `Clone`, because a graph answer
/// is not (S4d).
#[derive(Debug)]
#[non_exhaustive]
pub enum ServingOutcome {
    /// Chapter 38.1.
    Generated(Box<ServingAnswer>),
    /// Chapter 38.2.
    Encoded(Box<EncoderAnswer>),
    /// ADR-0047: one tensor-graph run.
    Graph(Box<TensorGraphAnswer>),
}

impl ServingOutcome {
    /// A graph detection with its output half run ([`TensorGraphAnswer::complete`]); any other
    /// outcome as it is.
    ///
    /// # Errors
    /// The profile's refusal of the outputs.
    pub fn completed(self) -> ServingResult<Self> {
        match self {
            Self::Graph(answer) => Ok(Self::Graph(Box::new(answer.complete()?))),
            other => Ok(other),
        }
    }

    #[must_use]
    pub fn trace(&self) -> &ServingTrace {
        match self {
            Self::Generated(answer) => answer.trace(),
            Self::Encoded(answer) => answer.trace(),
            Self::Graph(answer) => answer.trace(),
        }
    }

    #[must_use]
    pub fn request(&self) -> RequestId {
        match self {
            Self::Generated(answer) => answer.request(),
            Self::Encoded(answer) => answer.request(),
            Self::Graph(answer) => answer.request(),
        }
    }

    /// The generation answer, refusing an encoder one.
    ///
    /// Here rather than at the call site because this enum is `#[non_exhaustive]`: a caller outside
    /// this crate cannot match it without a wildcard arm, and a wildcard is exactly what the stub
    /// critic hunts. The match below **is** exhaustive, in the crate that owns the variants, so a
    /// flow added later is a compile error here rather than a silent fall-through there.
    pub fn into_generated(self) -> ServingResult<ServingAnswer> {
        match self {
            Self::Generated(answer) => Ok(*answer),
            Self::Encoded(_) => Err(ServingRefusal::NotAnEncoderRequest {
                subject: "a generation answer was asked of an encoder request",
            }),
            Self::Graph(_) => Err(ServingRefusal::WrongAnswerClass {
                subject: "a generation answer was asked of a tensor-graph request",
            }),
        }
    }

    /// The generated text, or nothing for an encoder answer.
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Generated(answer) => Some(answer.text()),
            Self::Encoded(_) | Self::Graph(_) => None,
        }
    }
}

/// The one public entry of the serving core.
#[derive(Debug)]
pub struct ServingEntry {
    gate: AuthenticationGate,
    configuration: ServingConfiguration,
    governor: TenantGovernor,
    /// The reasoning span this deployment declares, if it declares one.
    ///
    /// A deployment property and not a request one, deliberately: which strings a model thinks
    /// between is a fact about the model file and the template that was chosen for it, and a client
    /// that could name them could make this entry throw half of somebody else's answer into a field
    /// their client is not showing. `TF-P02-022`'s evidence carries the argument.
    ///
    /// Declaring nothing is [`ReasoningSpan::none`], which is what every caller written before this
    /// existed gets, and it means the answer is one field — exactly what it was.
    reasoning: ReasoningSpan,
    /// How a client's images are read ([`Self::reading_images`]); none for a server that loaded no vision tower.
    images: Option<crate::pictures::PictureReader>,
    /// The models that have said their stable prefix could not be measured: once a model (one entry serves every
    /// model of a server).
    stable_prefix_unmeasured_said: std::collections::BTreeSet<String>,
    /// Tokens besides the end-of-sequence token that end a run, from the model file.
    stop_tokens: Vec<u32>,
    /// **How a reranking request becomes scores** (TF-P02-079): the cosine of pooled vectors, or a
    /// cross-encoder over each (query, document) pair rendered by the deployment's template. A
    /// deployment property for `reasoning`'s reason — which prompt a reranker was trained on is a
    /// fact about the model, not something a client chooses.
    rerank: crate::encoder_model::RerankScoring,
    /// **Whether the model behind this entry answers encoder requests only** (TF-P02-079 review
    /// LOW-7). An embedding model or a cross-encoder has no continuation, so a generation request
    /// is refused by identity at step 2, before its prompt is rendered or tokenized, rather than
    /// after a prefill at its first single-row pass.
    encoder_only: bool,
    /// The identifiers this entry hands out, in arrival order.
    ///
    /// Held here rather than taken from the request, so a client cannot choose the identity its
    /// request is committed under — which is a cache key, a slot key and an outbox key.
    next_request: u64,
}

impl ServingEntry {
    #[must_use]
    pub const fn new(
        gate: AuthenticationGate,
        configuration: ServingConfiguration,
        governor: TenantGovernor,
    ) -> Self {
        Self {
            gate,
            configuration,
            governor,
            reasoning: ReasoningSpan::none(),
            images: None,
            stable_prefix_unmeasured_said: std::collections::BTreeSet::new(),
            stop_tokens: Vec::new(),
            rerank: crate::encoder_model::RerankScoring::PooledCosine,
            encoder_only: false,
            next_request: 1,
        }
    }

    /// **The prefill chunk this entry's configuration pins** (`ConfigKey::PrefillChunkTokens`), the chunk a
    /// preparation asks the runtime about when it decides whether a prompt's stable prefix is read; `None` where the
    /// configuration names none.
    #[must_use]
    pub fn prefill_chunk_tokens(&self) -> Option<usize> {
        self.configuration
            .hardware(ConfigKey::PrefillChunkTokens)
            .ok()
            .and_then(|chunk| usize::try_from(chunk.value()).ok())
    }

    /// The same entry, dividing a thinking model's answer at these markers.
    ///
    /// A builder rather than a fourth argument to [`Self::new`]: every composition that does not
    /// serve a thinking model says nothing and gets what it had, and the one that does says it in
    /// one place.
    #[must_use]
    pub fn declaring_reasoning(mut self, span: ReasoningSpan) -> Self {
        self.reasoning = span;
        self
    }

    /// The same entry reading a client's images for the vision tower its runtime was attached to
    /// ([`crate::execute::ExecutorFlowRuntime::with_tower`]). An entry told of none refuses a request with an image
    /// before it decodes one.
    #[must_use]
    pub fn reading_images(mut self, reader: crate::pictures::PictureReader) -> Self {
        self.images = Some(reader);
        self
    }

    /// The same entry ending a run on these tokens besides the end-of-sequence token: the
    /// end-of-generation tokens the model file declares.
    #[must_use]
    pub fn declaring_stop_tokens(mut self, tokens: Vec<u32>) -> Self {
        self.stop_tokens = tokens;
        self
    }

    /// The same entry, answering a reranking request the way `scoring` says (TF-P02-079).
    #[must_use]
    pub fn declaring_rerank(mut self, scoring: crate::encoder_model::RerankScoring) -> Self {
        self.rerank = scoring;
        self
    }

    /// The same entry, refusing generation requests: its model answers encoder requests only.
    #[must_use]
    pub const fn answering_encoder_requests_only(mut self) -> Self {
        self.encoder_only = true;
        self
    }

    /// The reranking this entry was built with.
    #[must_use]
    pub const fn rerank(&self) -> &crate::encoder_model::RerankScoring {
        &self.rerank
    }

    /// The reasoning span this entry was built with.
    #[must_use]
    pub const fn reasoning(&self) -> &ReasoningSpan {
        &self.reasoning
    }

    #[must_use]
    pub const fn configuration(&self) -> &ServingConfiguration {
        &self.configuration
    }

    #[must_use]
    pub const fn gate(&self) -> &AuthenticationGate {
        &self.gate
    }

    #[must_use]
    pub const fn governor(&self) -> &TenantGovernor {
        &self.governor
    }

    /// **The entry.** Chapter 38.1 for a generation request, chapter 38.2 for an encoder one.
    ///
    /// Everything before the branch is common: authentication, validation, version pinning, the
    /// chat template, tokenization, the live re-check and the quota. The two flows differ from
    /// admission onward, which is exactly where chapter 38.2 says they differ.
    ///
    /// Nine arguments, and they are not bundled. Each one is a different collaborator with a
    /// different lifetime — the ports are borrowed for the call, the runtime and the encoder are
    /// mutated by it, the clock and the audit outlive it — and a struct holding all of them would
    /// hide which of them the entry may change. The alternative this crate refuses is the one where
    /// a "context" object grows a field nobody notices.
    #[allow(clippy::too_many_arguments)]
    pub fn serve<R: FlowRuntime, E: EncoderModel, C: EmbeddingResultCache>(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        encoder: &mut E,
        results: &mut C,
        graph: Option<&mut dyn GraphModel>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        transport: &mut dyn OutputTransport,
    ) -> ServingResult<ServingOutcome> {
        // The clock starts before step 1. `ADR-0004` point 3 puts TTFT's origin at the moment the
        // transport hands the request over, so authentication, validation, the template and the
        // tokenizer are inside it — which is where a client experiences them.
        let opened_at = Instant::now();
        let mut timeline = EmissionTimeline::opened(opened_at);
        let mut trace = ServingTrace::new();

        match request.service() {
            ServiceClass::Generation => {
                let prepared =
                    self.prepare(request, ports, clock, audit, &mut trace, &|chunk| {
                        runtime.reads_stable_prefix(chunk)
                    })?;
                let mut answer = self.generate(
                    request,
                    prepared,
                    runtime,
                    clock,
                    audit,
                    transport,
                    &mut timeline,
                    trace,
                )?;
                // The entry's own wall clock, closed here because here is where the entry ends.
                answer.entry_wall = opened_at.elapsed();
                Ok(ServingOutcome::Generated(Box::new(answer)))
            }
            ServiceClass::Embedding | ServiceClass::Reranking => {
                let prepared =
                    self.prepare(request, ports, clock, audit, &mut trace, &|_| false)?;
                let answer = self.encode(
                    request,
                    prepared,
                    encoder,
                    results,
                    clock,
                    audit,
                    &mut timeline,
                    trace,
                )?;
                Ok(ServingOutcome::Encoded(Box::new(answer)))
            }
            ServiceClass::TensorGraph => {
                let mut answer = self.serve_graph(request, ports, graph, clock, audit, trace)?;
                answer.entry_wall = opened_at.elapsed();
                Ok(ServingOutcome::Graph(Box::new(answer)))
            }
        }
    }

    /// **The authentication a binary route makes before it receives a body** (S4d E4): the
    /// entry's own gate in full — verification, secure time, the policy in force and the expiry —
    /// without opening a context ([`crate::auth::AuthenticationGate::check_presented`]). The
    /// request is still authenticated again, and its scope and ownership checked, by
    /// [`Self::serve`].
    ///
    /// # Errors
    /// No verifier installed, or the gate's refusal of the credential.
    pub fn check_credential(
        &self,
        presented: &crate::auth::PresentedCredential,
        ports: &InstalledPorts<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<()> {
        self.gate
            .check_presented(presented, ports.verifier()?, clock, audit)
    }

    /// **[`Self::check_credential`], answering the caller's tenant** (S4d2, PM decisions R2 and
    /// B3): the same full authentication, opening nothing, so a receiving server can grant
    /// per-tenant readers and large-body slots before any body byte.
    ///
    /// # Errors
    /// No verifier installed, or the gate's refusal of the credential.
    pub fn credential_tenant(
        &self,
        presented: &crate::auth::PresentedCredential,
        ports: &InstalledPorts<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<tenta_core_types::TenantId> {
        self.gate
            .presented_context(presented, ports.verifier()?, clock, audit)
            .map(|context| context.tenant())
    }

    /// **Whether the caller may name this model (a graph's, and `GET /v1/models`'s), asked before the transport answers
    /// anything that depends on the name** (critic review of `a9a65652`, finding 5). A name this
    /// deployment does not serve, one the caller's scope may not run, and one the caller does not
    /// own are the **same** refusal — `RequestFieldUnknownVariant` on `model` with no list, `400` —
    /// so a caller cannot tell another tenant's model from no model, whatever it sends next: the
    /// declared file type and a raw frame's per-graph bound are only checked after this passes.
    /// It authenticates as [`Self::check_credential`] does and opens nothing; [`Self::serve`]
    /// still authenticates and checks scope and ownership again before any effect.
    ///
    /// # Errors
    /// The credential's refusals, a missing verifier or catalog, any catalog refusal other than an
    /// unknown name (passed through), or the one undisclosing refusal.
    pub fn check_model_visible(
        &self,
        presented: &crate::auth::PresentedCredential,
        model: &str,
        ports: &InstalledPorts<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<()> {
        let undisclosed = || ServingRefusal::RequestFieldUnknownVariant {
            field: "model",
            named: model.to_owned(),
            known: Vec::new(),
        };
        let context = self
            .gate
            .presented_context(presented, ports.verifier()?, clock, audit)?;
        let resolved = match ports.catalog()?.resolve(model) {
            Ok(resolved) => resolved,
            Err(ServingRefusal::RequestFieldUnknownVariant { .. }) => return Err(undisclosed()),
            Err(other) => return Err(other),
        };
        if context.admits(AuthorizedOperationKind::StepCommit).is_err()
            || resolved.requested_resources().admit(&context).is_err()
        {
            return Err(undisclosed());
        }
        Ok(())
    }

    /// **ADR-0047 §3: one pure tensor-graph run through the one entry** (S4c2c, PM D1–D7).
    ///
    /// Order, and what each refusal spends:
    ///
    /// 1. Accept: authentication.
    /// 2. Validate: the owned frame; every text-only field absent (D7); the frame's model in the
    ///    catalog; scope and ownership of every resolved resource; only then the Graph version
    ///    branch, so ownership precedes graph-kind disclosure.
    /// 3. PinVersions: the graph port is installed, is the resolved model and owner (D1), and its
    ///    loaded pins equal the catalog's (D2); the frame fits the loaded ports and both bridge
    ///    envelopes (D3).
    /// 4. Reserve: one workspace seat (D5). A busy seat is `GraphSeatsBusy`.
    ///
    ///    Every refusal up to here spends nothing: the governor is untouched.
    /// 5. The live re-check, then Admit: one request, zero tokens, one concurrency slot (D6).
    /// 6. The run. An ordinary plugin `BUSY` refunds the request and its tokens through
    ///    [`TenantGovernor::refund`] and releases the concurrency slot. A terminal `BUSY` or any
    ///    other fault settles zero tokens and releases the slot; the request stays counted.
    /// 7. The pins again and the live re-check before the answer; either refusal leaves the
    ///    request counted and releases the slot. Then the zero-token settlement, ReleaseResources
    ///    (the seat) and Finalize.
    ///
    /// No template, tokenizer, generation parameter, result cache, KV, prefix or decode state is
    /// read or written.
    ///
    /// **A task request (`/v1/vision/detect`, `run --image`) is admitted before its seat** (S4d2,
    /// PM decision R6): [`Self::admit_detection`] runs steps 1 to 3, the profile, the image header
    /// and the thresholds, then the live re-check and admission; the decode and the input half run
    /// next ([`AdmittedDetection::prepare`]), and [`Self::run_detection`] leases the seat, runs and
    /// answers. A receiving server runs the middle phase on its reader thread; this call runs all
    /// three inline, so the CLI and HTTP stay one path.
    fn serve_graph(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        graph: Option<&mut dyn GraphModel>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        trace: ServingTrace,
    ) -> ServingResult<TensorGraphAnswer> {
        // A task request runs the same three phases a receiving server runs on two threads
        // (S4d2, R6): admission, the decode and input half, then the seat and the run.
        if request.detection().is_some() {
            let admitted = self.admit_detection(
                request,
                ports,
                graph.as_deref().map(|graph| graph as &dyn GraphModel),
                clock,
                audit,
                trace,
            )?;
            let prepared = admitted
                .prepare()
                .map_err(|stop| self.settle_detection_stop(*stop))?;
            let graph = graph.ok_or(ServingRefusal::PortNotInstalled { port: GRAPH_PORT })?;
            return self.run_detection(prepared, graph, clock, audit);
        }
        match self
            .serve_tensors(&[request], ports, graph, clock, audit)
            .pop()
        {
            Some(Ok(ServingOutcome::Graph(answer))) => Ok(*answer),
            Some(Ok(_)) | None => Err(ServingRefusal::GraphRunFault {
                subject: "an empty answer",
            }),
            Some(Err(refusal)) => Err(refusal),
        }
    }

    /// **Several raw tensor-graph requests of one graph, in one plugin call** (G2): each is
    /// opened, admitted against the ports and admitted by the governor as [`Self::serve`] does one
    /// request, the ones that pass run together on one seat (at most the graph's
    /// [`GraphModel::run_width`] at a time), and each is checked again, settled or refunded on its
    /// own. A call refused for contention is run again one request at a time. The outcomes are
    /// in the order of `requests`.
    pub fn serve_tensors(
        &mut self,
        requests: &[&ServingRequest],
        ports: &InstalledPorts<'_>,
        graph: Option<&mut dyn GraphModel>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> Vec<ServingResult<ServingOutcome>> {
        let Some(graph) = graph else {
            // Without a graph port every request stops where it always stopped: after the steps
            // that come before the port is looked for.
            return requests
                .iter()
                .map(|request| {
                    Err(self
                        .stage_tensors(request, ports, None, clock, audit)
                        .err()
                        .unwrap_or(ServingRefusal::PortNotInstalled { port: GRAPH_PORT }))
                })
                .collect();
        };
        // The requests of a call are admitted together, so a tenant that may hold fewer in flight
        // than the call carries has its call cut: the rest wait for the first part to settle.
        let mut outcomes = Vec::with_capacity(requests.len());
        let mut rest = requests;
        while !rest.is_empty() {
            let (answered, taken) =
                self.serve_tensors_round(rest, ports, &mut *graph, clock, audit);
            outcomes.extend(answered);
            rest = rest.get(taken.max(1)..).unwrap_or_default();
        }
        outcomes
    }

    /// The leading requests of `requests` that fit the tenant's concurrency, admitted, run as one
    /// call and finished; their outcomes and how many requests they were.
    fn serve_tensors_round(
        &mut self,
        requests: &[&ServingRequest],
        ports: &InstalledPorts<'_>,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> (Vec<ServingResult<ServingOutcome>>, usize) {
        let mut staged: Vec<(&ServingRequest, ServingResult<StagedTensors>, RunSlot)> =
            Vec::with_capacity(requests.len());
        for request in requests {
            let outcome = self.stage_tensors(request, ports, Some(&*graph), clock, audit);
            let holds = staged.iter().any(|(_, staged, _)| staged.is_ok());
            if holds && matches!(outcome, Err(ServingRefusal::ConcurrencyExceeded { .. })) {
                break;
            }
            staged.push((*request, outcome, RunSlot::Ready));
        }
        let taken = staged.len();
        let mut ready: Vec<&mut (&ServingRequest, ServingResult<StagedTensors>, RunSlot)> = staged
            .iter_mut()
            .filter(|(_, staged, _)| staged.is_ok())
            .collect();
        for group in ready.chunks_mut(graph.run_width().max(1)) {
            let members: Vec<&ServingRequest> = group.iter().map(|item| item.0).collect();
            let outcomes = run_frames(
                graph,
                &members,
                &|request| request.tensor_frame(),
                &|request| request.frame_funding(),
            );
            for (item, outcome) in group.iter_mut().zip(outcomes) {
                item.2 = RunSlot::of(outcome);
            }
        }
        drop(ready);
        let outcomes = staged
            .into_iter()
            .map(|(_, staged, slot)| {
                staged.and_then(|staged| {
                    self.finish_staged_tensors(staged, slot, graph, clock, audit)
                })
            })
            .collect();
        (outcomes, taken)
    }

    /// **One raw tensor-graph request staged and its call put on its way** (ABI 67): opened, admitted and admitted by the
    /// governor as [`Self::serve_tensors`] does, its frame submitted on the graph's own seats ([`GraphModel::submit_many`]).
    /// On a graph that keeps calls in flight the call is still running on the device when this returns, so a caller may put
    /// a call of another graph, or another call of this one where it holds a second set of seats, on its way beside it;
    /// [`Self::finish_tensor`] collects it and finishes the request, and is owed before the graph's next word but a submit.
    pub fn submit_tensor(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> HeldTensor {
        let staged = self.stage_tensors(request, ports, Some(&*graph), clock, audit);
        let pending = staged.is_ok().then(|| {
            (|| {
                let seat = graph.lease_call(1)?;
                let frame = request.tensor_frame()?;
                Ok(graph.submit_many(seat, &[frame], &[request.frame_funding()]))
            })()
            .unwrap_or_else(|refusal| crate::ports::PendingGraphRun::answered(Err(refusal)))
        });
        HeldTensor { staged, pending }
    }

    /// **The request [`Self::submit_tensor`] put on its way, finished**: its call collected ([`GraphModel::settle`]), checked
    /// again, settled or refunded as [`Self::serve_tensors`] finishes a request. A call refused for contention (a busy seat or
    /// run) answers that refusal, which refunds the request; the caller may serve it again once a call it holds is collected.
    pub fn finish_tensor(
        &mut self,
        held: HeldTensor,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<ServingOutcome> {
        let HeldTensor { staged, pending } = held;
        let slot = match pending {
            Some(pending) => match graph.settle(pending) {
                Ok(mut runs) if runs.len() == 1 => RunSlot::Ran(runs.remove(0), 1),
                Ok(_) => RunSlot::Stopped(ServingRefusal::GraphRunFault {
                    subject: "answered count",
                }),
                Err(refusal) => RunSlot::Stopped(refusal),
            },
            None => RunSlot::Ready,
        };
        staged.and_then(|staged| self.finish_staged_tensors(staged, slot, graph, clock, audit))
    }

    /// One staged raw request after its call: checked again, settled or refunded, and answered.
    fn finish_staged_tensors(
        &mut self,
        staged: StagedTensors,
        slot: RunSlot,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<ServingOutcome> {
        let StagedTensors {
            context,
            pinned,
            configuration,
            mut trace,
            opened_at,
            hold,
            identifier,
        } = staged;
        let (run, width) = match slot {
            RunSlot::Ran(run, width) => (run, width),
            RunSlot::Stopped(refusal) => {
                // An ordinary contention refusal refunds the request; anything else keeps it counted.
                if is_contention(&refusal) {
                    self.governor.refund(hold);
                } else {
                    self.governor.settle(hold, 0);
                }
                return Err(refusal);
            }
            RunSlot::Ready => {
                self.governor.settle(hold, 0);
                return Err(ServingRefusal::GraphRunFault {
                    subject: "a request without an answer",
                });
            }
        };
        let checked = (|| -> ServingResult<()> {
            pinned.still_current(graph.current_versions())?;
            self.gate.still_authorised(
                &context,
                clock,
                AuthorizedOperationKind::OutboxDispatch,
                audit,
            )?;
            Ok(())
        })();
        self.governor.settle(hold, 0);
        checked?;
        trace.entered(FlowStep::ReleaseResources);
        trace.entered(FlowStep::Finalize);
        // a raw answer leaves with its client: its storage is trimmed to its bytes and never given back
        let run = run.trimmed();
        Ok(ServingOutcome::Graph(Box::new(TensorGraphAnswer {
            request: identifier,
            outputs: run.outputs,
            alignment_copies: run.alignment_copies,
            run_wall: run.run_wall,
            run_width: width,
            entry_wall: opened_at.elapsed(),
            configuration,
            trace,
            detection: None,
            pending: None,
            raw_funding: None,
            kept: None,
            funding: run.funding,
        })))
    }

    /// One raw request up to its run: opened, its frame admitted against the ports, authorised
    /// again and admitted by the governor.
    fn stage_tensors(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        graph: Option<&dyn GraphModel>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<StagedTensors> {
        let opened =
            self.open_graph_request(request, ports, graph, clock, audit, ServingTrace::new())?;
        let graph = graph.ok_or(ServingRefusal::PortNotInstalled { port: GRAPH_PORT })?;
        let GraphOpened {
            context,
            pinned,
            configuration,
            mut trace,
            opened_at,
        } = opened;
        // A raw frame against the loaded ports, before a seat or the quota.
        let frame = request.tensor_frame()?;
        graph.admit_inputs(&frame)?;
        trace.entered(FlowStep::Reserve);
        self.gate
            .still_authorised(&context, clock, AuthorizedOperationKind::StepCommit, audit)?;
        let Some(now) = clock.now() else {
            return Err(ServingRefusal::PolicySourceUnreachable {
                subject: "secure time",
            });
        };
        trace.entered(FlowStep::Admit);
        let hold = self.governor.admit(context.tenant(), 0, now)?;
        let identifier = match self.take_request_id() {
            Ok(identifier) => identifier,
            Err(refusal) => {
                self.governor.settle(hold, 0);
                return Err(refusal);
            }
        };
        Ok(StagedTensors {
            context,
            pinned,
            configuration,
            trace,
            opened_at,
            hold,
            identifier,
        })
    }

    /// **Steps 1 to 3 of a tensor-graph request, for both routes**: authentication; the request's
    /// model (a raw frame's own name, a task request's form field); every text-only field absent
    /// (D7); the catalog, scope and ownership before the Graph version branch; then the graph port
    /// is the resolved model and owner (D1) and its loaded pins equal the catalog's (D2). Spends
    /// nothing.
    fn open_graph_request(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        graph: Option<&dyn GraphModel>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        mut trace: ServingTrace,
    ) -> ServingResult<GraphOpened> {
        let opened_at = Instant::now();
        trace.entered(FlowStep::Accept);
        let context =
            self.gate
                .authenticate(request.credential(), ports.verifier()?, clock, audit)?;

        trace.entered(FlowStep::Validate);
        let frame = match request.detection() {
            Some(_) => None,
            None => Some(request.tensor_frame()?),
        };
        let model = frame.as_ref().map_or(request.model(), TensorFrame::model);
        refuse_text_only_fields(request)?;
        let resolved = ports.catalog()?.resolve(model)?;
        context
            .admits(AuthorizedOperationKind::StepCommit)
            .map_err(ServingRefusal::Authorization)?;
        resolved.requested_resources().admit(&context)?;
        let pinned = resolved.versions.graph()?.clone();

        trace.entered(FlowStep::PinVersions);
        let configuration = self.configuration.snapshot();
        let graph = graph.ok_or(ServingRefusal::PortNotInstalled { port: GRAPH_PORT })?;
        if graph.model() != model {
            return Err(ServingRefusal::GraphModelMismatch { subject: "model" });
        }
        if graph.owner() != resolved.owner {
            return Err(ServingRefusal::GraphModelMismatch { subject: "owner" });
        }
        pinned.still_current(graph.current_versions())?;
        Ok(GraphOpened {
            context,
            pinned,
            configuration,
            trace,
            opened_at,
        })
    }

    /// **Phase 1 of a detection request** (S4d2, PM decision R6/B1): everything that refuses
    /// before a decoded byte — [`Self::open_graph_request`], the graph's profile, the image
    /// header against `image-decode` v1's limits and the thresholds — then the live re-check and
    /// **admission: one request, zero tokens, one concurrency slot**. The request is spent from
    /// here.
    ///
    /// **Admission now precedes the seat**, reversing the order [`Self::serve_graph`] documents
    /// for a raw frame: the seat is leased in phase 2 ([`Self::run_detection`]), on the serving
    /// loop, after the decode, so a decode never holds a seat. A busy seat there refunds the
    /// request, as a busy run does.
    ///
    /// The answer is a `Send` token that owns the request, its body and funding, and the
    /// [`AdmissionHold`]: a receiving thread decodes with it ([`AdmittedDetection::prepare`]) and
    /// phase 2 consumes it by value. A token dropped on any path that does not reach phase 2
    /// settles zero tokens and releases its concurrency slot through the hold's drop; the request
    /// stays counted.
    ///
    /// # Errors
    /// Every refusal of steps 1 to 3, a graph without a profile (`TaskNotServed`), the image
    /// header's refusal, a threshold outside `[0, 1]`, the live re-check and the quota. None
    /// spends anything.
    pub fn admit_detection<R: std::borrow::Borrow<ServingRequest>>(
        &mut self,
        request: R,
        ports: &InstalledPorts<'_>,
        graph: Option<&dyn GraphModel>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        trace: ServingTrace,
    ) -> ServingResult<AdmittedDetection<R>> {
        let mut opened =
            self.open_graph_request(request.borrow(), ports, graph, clock, audit, trace)?;
        let graph = graph.ok_or(ServingRefusal::PortNotInstalled { port: GRAPH_PORT })?;
        let (file, task) = request
            .borrow()
            .detection()
            .ok_or(ServingRefusal::TensorFrame)?;
        let profile = graph.profile().ok_or(ServingRefusal::TaskNotServed {
            task: VISION_DETECT_TASK,
        })?;
        let header = ImageHeader::read(file, &IMAGE_LIMITS).map_err(ServingRefusal::Image)?;
        let thresholds = profile
            .thresholds(task.score_threshold, task.iou_threshold)
            .map_err(|_| ServingRefusal::Multipart {
                at: "a threshold outside [0, 1]",
            })?;
        self.gate.still_authorised(
            &opened.context,
            clock,
            AuthorizedOperationKind::StepCommit,
            audit,
        )?;
        let Some(now) = clock.now() else {
            return Err(ServingRefusal::PolicySourceUnreachable {
                subject: "secure time",
            });
        };
        opened.trace.entered(FlowStep::Admit);
        let hold = self.governor.admit(opened.context.tenant(), 0, now)?;
        let identifier = self.take_request_id()?;
        Ok(AdmittedDetection {
            request,
            header,
            profile,
            element: graph.input_element(),
            thresholds,
            opened,
            identifier,
            hold,
        })
    }

    /// **What a phase that stopped between admission and the run spends** (S4d2, B1): an
    /// ordinary contention refusal (a growth of the reservation, `GraphMemoryBusy`) refunds the
    /// request, as a busy run does; anything else settles zero tokens and keeps it counted. The
    /// hold's concurrency slot is released either way. Answers the refusal to report.
    pub fn settle_detection_stop(&mut self, stop: DetectionStop) -> ServingRefusal {
        let DetectionStop { refusal, hold } = stop;
        if is_contention(&refusal) {
            self.governor.refund(hold);
        } else {
            self.governor.settle(hold, 0);
        }
        refusal
    }

    /// **Phase 2 of a detection request** (S4d2, R6), on the thread that owns the graph: the pins
    /// and the live authorisation again, the prepared input frame admitted against the loaded
    /// ports, **then** the seat, the one raw run, the profile's output half, the pins and the
    /// live re-check before the answer, and the zero-token settlement. Consumes the token and its
    /// hold by value. A busy seat or run, or a contended growth, refunds the request; any other
    /// refusal settles zero tokens and keeps it counted.
    ///
    /// # Errors
    /// As described; the hold's concurrency slot is released on every path.
    pub fn run_detection<R: std::borrow::Borrow<ServingRequest>>(
        &mut self,
        prepared: PreparedDetection<R>,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<TensorGraphAnswer> {
        self.run_detections(vec![prepared], graph, clock, audit)
            .pop()
            .unwrap_or(Err(ServingRefusal::GraphRunFault {
                subject: "an empty answer",
            }))
            .and_then(TensorGraphAnswer::complete)
    }

    /// **Phase 2 of several detection requests of one graph, in one plugin call** (G2): each is
    /// checked against the ports as [`Self::run_detection`] checks it, the ones that pass run
    /// together on one seat (at most the graph's [`GraphModel::run_width`] at a time), and each is
    /// finished, settled or refunded on its own. A call refused for contention is run again one
    /// request at a time, so a batch refuses nothing a single request would not. The answers are
    /// in the order of `batch`, each with its output half still to run
    /// ([`TensorGraphAnswer::complete`]).
    pub fn run_detections<R: std::borrow::Borrow<ServingRequest>>(
        &mut self,
        batch: Vec<PreparedDetection<R>>,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> Vec<ServingResult<TensorGraphAnswer>> {
        let held = self.submit_detections(batch, graph, clock, audit);
        self.finish_detections(held, graph, clock, audit)
    }

    /// **[`Self::run_detections`]'s first half** (ABI 67): every request checked, and the ones that pass put on their way
    /// on the graph ([`GraphModel::submit_many`], at most the graph's call width a call). On a graph that keeps calls in
    /// flight the last call is still running on the device when this returns; [`Self::finish_detections`] collects it
    /// and finishes every request, and is owed before any other word of this graph.
    pub(crate) fn submit_detections<R: std::borrow::Borrow<ServingRequest>>(
        &mut self,
        mut batch: Vec<PreparedDetection<R>>,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> HeldDetections<R> {
        let mut slots: Vec<RunSlot> = batch
            .iter_mut()
            .map(
                |prepared| match self.check_detection(prepared, &*graph, clock, audit) {
                    Ok(()) => RunSlot::Ready,
                    Err(refusal) => RunSlot::Stopped(refusal),
                },
            )
            .collect();
        let ready: Vec<usize> = slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| matches!(slot, RunSlot::Ready))
            .map(|(index, _)| index)
            .collect();
        let mut held: Option<(Vec<usize>, crate::ports::PendingGraphRun)> = None;
        for group in ready.chunks(graph.run_width().max(1)) {
            // one call in flight at a time from here: the one before is collected before the next is put on its way
            if let Some((members, pending)) = held.take() {
                settle_into(graph, &batch, &mut slots, &members, pending);
            }
            let members: Vec<&PreparedDetection<R>> =
                group.iter().filter_map(|index| batch.get(*index)).collect();
            held = Some((group.to_vec(), submit_frames(graph, &members)));
        }
        HeldDetections { batch, slots, held }
    }

    /// **[`Self::run_detections`]'s second half** (ABI 67): the call [`Self::submit_detections`] left in flight collected,
    /// and every request finished, settled or refunded on its own, in the batch's order.
    pub(crate) fn finish_detections<R: std::borrow::Borrow<ServingRequest>>(
        &mut self,
        held: HeldDetections<R>,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> Vec<ServingResult<TensorGraphAnswer>> {
        let HeldDetections {
            batch,
            mut slots,
            held,
        } = held;
        if let Some((members, pending)) = held {
            settle_into(graph, &batch, &mut slots, &members, pending);
        }
        batch
            .into_iter()
            .zip(slots)
            .map(|(prepared, slot)| self.finish_detection(prepared, slot, graph, clock, audit))
            .collect()
    }

    /// One prepared request against the loaded ports and the live policy, before any seat: the
    /// model, the pins, the authorisation, the frame and its admission.
    fn check_detection<R: std::borrow::Borrow<ServingRequest>>(
        &mut self,
        prepared: &mut PreparedDetection<R>,
        graph: &dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<()> {
        let request = prepared.admitted.request.borrow();
        if graph.model() != request.model() {
            return Err(ServingRefusal::GraphModelMismatch { subject: "model" });
        }
        prepared
            .admitted
            .opened
            .pinned
            .still_current(graph.current_versions())?;
        self.gate.still_authorised(
            &prepared.admitted.opened.context,
            clock,
            AuthorizedOperationKind::StepCommit,
            audit,
        )?;
        let frame = detection_frame(prepared)?;
        graph.admit_inputs(&frame)?;
        prepared.admitted.opened.trace.entered(FlowStep::Reserve);
        Ok(())
    }

    /// One request after the call: refused where it stopped, or its raw outputs turned into the
    /// profile's answer, the pins and the authorisation checked again, and the request settled.
    fn finish_detection<R: std::borrow::Borrow<ServingRequest>>(
        &mut self,
        prepared: PreparedDetection<R>,
        slot: RunSlot,
        graph: &mut dyn GraphModel,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<TensorGraphAnswer> {
        let PreparedDetection {
            admitted,
            input,
            input_charge,
            geometry,
            width,
            height,
            decode_wall,
            preprocess_wall,
        } = prepared;
        let AdmittedDetection {
            request,
            header,
            profile,
            element: _,
            thresholds,
            opened,
            identifier,
            hold,
        } = admitted;
        let GraphOpened {
            context,
            pinned,
            configuration,
            trace,
            opened_at,
        } = opened;
        let mut trace = trace;
        let RunSlot::Ran(run, width_of_call) = slot else {
            let refusal = match slot {
                RunSlot::Stopped(refusal) => refusal,
                _ => ServingRefusal::GraphRunFault {
                    subject: "a request without an answer",
                },
            };
            // The tensor before the reservation that funds it: a return would drop the
            // destructured locals in reverse order, refunding the charge while the tensor is
            // still held.
            drop(input);
            drop(input_charge);
            return Err(self.settle_detection_stop(DetectionStop { refusal, hold }));
        };
        drop(input);
        drop(input_charge);
        let answered = (|| {
            let base = request
                .borrow()
                .frame_funding()
                .ok_or(ServingRefusal::GraphRunFault {
                    subject: "a detection request without its body's reservation",
                })?;
            base.grow(profile.answer_demand()).map_err(growth_refusal)
        })();
        let answer_charge = match answered {
            Ok(answer_charge) => answer_charge,
            Err(refusal) => return Err(self.settle_detection_stop(DetectionStop { refusal, hold })),
        };
        pinned.still_current(graph.current_versions())?;
        self.gate.still_authorised(
            &context,
            clock,
            AuthorizedOperationKind::OutboxDispatch,
            audit,
        )?;
        self.governor.settle(hold, 0);
        trace.entered(FlowStep::ReleaseResources);
        trace.entered(FlowStep::Finalize);
        Ok(TensorGraphAnswer {
            request: identifier,
            outputs: run.outputs,
            alignment_copies: run.alignment_copies,
            run_wall: run.run_wall,
            run_width: width_of_call,
            entry_wall: opened_at.elapsed(),
            configuration,
            trace,
            detection: None,
            pending: Some(Box::new(PendingDetection {
                profile,
                thresholds,
                geometry,
                format: header.format(),
                width,
                height,
                orientation: header.orientation().value(),
                decode_wall,
                preprocess_wall,
            })),
            raw_funding: Some(run.funding),
            kept: run.kept,
            // The output half's reservation funds the detections once the raw outputs and their
            // reservation are dropped.
            funding: answer_charge,
        })
    }

    /// **The pictures of `request`, each one's placeholder in `tokens` written out to a pad for every row the tower will
    /// answer** (ADR-0065 section 4), before the flow plan and the admission, so the promise and the reservation count
    /// the rows. `None`, and `tokens` as they were, for a request without a picture.
    ///
    /// # Errors
    ///
    /// As [`Self::prepare_images`], and a vocabulary without the reader's pad or closing token.
    fn place_images(
        &self,
        request: &ServingRequest,
        encoder: &dyn crate::ports::PromptEncoder,
        tokens: &mut Vec<u32>,
    ) -> ServingResult<Option<std::sync::Arc<crate::pictures::Pictures>>> {
        let Some((own, reader)) = self.prepare_images(request)? else {
            return Ok(None);
        };
        let id = |spelling| {
            encoder
                .token_id_of(spelling)
                .ok_or_else(|| ServingRefusal::ChatTemplateLacks {
                    field: "image_url".to_owned(),
                    reason: format!("the model's vocabulary has no {spelling}"),
                })
        };
        let closing = reader.closing().map(id).transpose()?;
        let rows: Vec<usize> = own.images.iter().map(|image| image.rows).collect();
        *tokens = crate::image_input::expand_image_pads(tokens, id(reader.pad())?, closing, &rows)?;
        Ok(Some(own))
    }

    /// Every image of `request` in prompt order as the loaded tower reads it, and the reader, or neither where the
    /// request carries no image.
    ///
    /// # Errors
    ///
    /// A request with an image to a server that loaded no tower, or an image the reader refuses.
    fn prepare_images(
        &self,
        request: &ServingRequest,
    ) -> ServingResult<
        Option<(
            std::sync::Arc<crate::pictures::Pictures>,
            crate::image_input::ImageReader,
        )>,
    > {
        if !request.has_pictures() {
            return Ok(None);
        }
        let reader = self
            .images
            .as_ref()
            .ok_or_else(|| ServingRefusal::ChatTemplateLacks {
                field: "image_url".to_owned(),
                reason: "this server loaded no vision tower for the model".to_owned(),
            })?;
        let pictures = reader.of_request(request)?;
        Ok(pictures.map(|own| (own, *reader.image())))
    }

    /// Steps 1 to 6, plus the live re-check and the quota, for both flows.
    ///
    /// `measures_stable_prefix` answers, for the request's prefill chunk, whether the prompt's stable prefix is read
    /// (the runtime's [`crate::ports::FlowRuntime::reads_stable_prefix`]): the second rendering and its short encode
    /// are paid only then.
    pub(crate) fn prepare(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        trace: &mut ServingTrace,
        measures_stable_prefix: &dyn Fn(usize) -> bool,
    ) -> ServingResult<PreparedRequest> {
        if request.service() == ServiceClass::TensorGraph {
            return Err(NOT_TEXT);
        }
        // Step 1. Recorded here because it happens here: `tenta-request-runtime`'s recorder also
        // enters `Accept`, `Validate` and `PinVersions` when `AcceptedRequest::accept` runs, and
        // both are true — the entry authenticates and resolves, the flow re-checks scope and
        // ownership. `ServingTrace::distinct` is the chapter-ordered set of what happened, and the
        // encoder flow, which opens no `RequestFlow` at all, would otherwise have no record of the
        // first three steps it really did perform.
        trace.entered(FlowStep::Accept);
        let context =
            self.gate
                .authenticate(request.credential(), ports.verifier()?, clock, audit)?;

        // Step 2, first half: the resolution of the model, against its own owning tenant.
        trace.entered(FlowStep::Validate);
        let catalog = ports.catalog()?;
        let resolved = catalog.resolve(request.model())?;
        let text_versions = resolved.versions.text()?;
        if self.encoder_only && request.service() == ServiceClass::Generation {
            return Err(ServingRefusal::GenerationNotServed {
                model: request.model().to_owned(),
            });
        }

        // Step 2, second half, and step 3: the configuration this request is answered under, with
        // the request's own overrides as the strongest model level.
        trace.entered(FlowStep::PinVersions);
        let configuration = self
            .configuration
            .with_request_overrides(request.overrides())?;
        let snapshot = configuration.snapshot();
        // **An encoder request generates nothing**, so it reads no `max-tokens`: a server that
        // declares none — generation requests then carry their own — still answers embeddings and
        // reranking (TF-P02-079). Its quota charge is the tokens it generates, none.
        let max_tokens = match request.service() {
            ServiceClass::Generation => match configuration.model(ConfigKey::MaxTokens) {
                Ok(resolved) => resolved.value(),
                // **A request that is silent about `max_tokens`, on a server whose hierarchy
                // declares none, generates up to the deployment's ceiling** rather than being
                // refused: the missing key is the server's own gap, and answering it as
                // `500 internal refusal` blamed nobody and helped nobody. The ceiling is the hard
                // limit, then the capability bound; with neither the refusal stands.
                Err(ServingRefusal::ConfigurationValueMissing { key }) => configuration
                    .limits()
                    .bound(ConfigKey::MaxTokens)
                    .or_else(|| configuration.verifier().bound(ConfigKey::MaxTokens))
                    .ok_or(ServingRefusal::ConfigurationValueMissing { key })?,
                Err(other) => return Err(other),
            },
            ServiceClass::Embedding | ServiceClass::Reranking => 0,
            ServiceClass::TensorGraph => return Err(NOT_TEXT),
        };
        let top_p = configuration.model(ConfigKey::TopPMilli)?.value();
        // a composition that names no top-k bound sets none
        let top_k = match configuration.model(ConfigKey::TopK) {
            Ok(value) => value.value(),
            Err(ServingRefusal::ConfigurationValueMissing { .. }) => 0,
            Err(other) => return Err(other),
        };
        // a temperature nobody named, neither the request nor the model's file, is the one default's
        let temperature = match configuration.model(ConfigKey::TemperatureMilli) {
            Ok(value) => value.value(),
            Err(ServingRefusal::ConfigurationValueMissing { .. }) => {
                crate::sampling::unnamed_temperature_milli(top_p, top_k)
            }
            Err(other) => return Err(other),
        };

        // Steps 4 and 5, performed by ports and refused when none is installed.
        //
        // The chat template is step 4 of chapter 38.1 and has no counterpart in 38.2: an encoder
        // request carries inputs, not a conversation, and rendering one through a chat template
        // would put role markers into an embedding. So the template step is entered for a
        // generation request and genuinely does not happen for an encoder one — which is what the
        // trace then says.
        let template = ports.template()?;
        let call_format = template.call_format();
        let prompt_encoder = ports.encoder()?;
        let preprocessing = PreprocessingVersions {
            template: template.template_version(),
            tokenizer: prompt_encoder.tokenizer_version(),
        };
        let mut tokens = Vec::new();
        let mut input_tokens = Vec::new();
        let mut pictures = None;
        let mut reasoning_open = false;
        // what of the prompt a following turn's prompt begins with ([`stable_prefix_of`]); none where it is not
        // measured or the framing has no generation prompt
        let mut stable_prefix_tokens = None;
        // The encode, timed where it happens. The `Instant` is taken inside each arm rather than
        // around the match, because the generation arm renders the chat template first and the
        // template's cost is step 4's, not the tokenizer's: a span opened before the match would
        // report the render as tokenization and make the rate below describe two steps.
        let tokenize_started;
        // the encode's wall where this request's prompt was made at an earlier preparation, or by its gatherer
        let mut kept_wall = None;
        // **whether the prompt's stable prefix is read** (a model whose snapshot store promises exact cuts on a grid
        // finer than its prefill chunk: the end cut of a prompt's last chunk), asked of the runtime as it stands now;
        // never of a prompt with images (a seat holding image rows publishes no prefix, and their pads move every count)
        let reads = request.service() == ServiceClass::Generation
            && !request.has_pictures()
            && configuration
                .hardware(ConfigKey::PrefillChunkTokens)
                .ok()
                .and_then(|chunk| usize::try_from(chunk.value()).ok())
                .is_some_and(measures_stable_prefix);
        // **the prompt its gatherer made, where it is exactly what this preparation would make**
        // ([`crate::gathered_prompt`]): these ports made it, under these versions and this span, and its stable prefix
        // was measured to its end wherever this preparation reads one
        let gathered = match request.service() {
            ServiceClass::Generation
                if request
                    .kept_prompt(&preprocessing, &self.reasoning)
                    .is_none() =>
            {
                request
                    .gathered_prompt(template, prompt_encoder, &preprocessing, &self.reasoning)
                    .filter(|gathered| gathered.measured() || !reads)
            }
            _ => None,
        };
        match request.service() {
            // **a request put back to its queue is rendered and tokenized once** ([`crate::request::KeptPrompt`]):
            // everything else of this function is asked again
            ServiceClass::Generation
                if request
                    .kept_prompt(&preprocessing, &self.reasoning)
                    .is_some() =>
            {
                // the steps are this request's: it was rendered and tokenized at its first preparation
                trace.entered(FlowStep::ApplyChatTemplate);
                trace.entered(FlowStep::Tokenize);
                tokenize_started = Instant::now();
                if let Some(kept) = request.kept_prompt(&preprocessing, &self.reasoning) {
                    tokens.clone_from(&kept.tokens);
                    reasoning_open = kept.reasoning_open;
                    stable_prefix_tokens = kept.stable_prefix_tokens;
                    kept_wall = Some(kept.tokenize_wall);
                }
                // the kept tokens carry the pictures' pads
                pictures = self.prepare_images(request)?.map(|own| own.0);
            }
            // **the prompt its gatherer made**: rendered and tokenized off the loop by these very ports, or refused
            // there as it would be here; the stable prefix is taken where this preparation reads it
            ServiceClass::Generation if gathered.is_some() => {
                trace.entered(FlowStep::ApplyChatTemplate);
                tokenize_started = Instant::now();
                if let Some(gathered) = gathered {
                    let made = gathered.made().as_ref().map_err(Clone::clone)?;
                    trace.entered(FlowStep::Tokenize);
                    tokens.clone_from(&made.tokens);
                    reasoning_open = made.reasoning_open;
                    stable_prefix_tokens = made.stable_prefix_tokens.filter(|_| reads);
                    kept_wall = Some(made.tokenize_wall);
                    // what its measurement met is said as this preparation's own measurement would have said it
                    if reads {
                        for note in gathered.notes() {
                            say_stable_note(
                                &mut self.stable_prefix_unmeasured_said,
                                request.model(),
                                note,
                            );
                        }
                    }
                    pictures = self.place_images(request, prompt_encoder, &mut tokens)?;
                    // kept as this preparation would have kept it: the gatherer's own where the figures agree
                    let as_made =
                        pictures.is_none() && stable_prefix_tokens == made.stable_prefix_tokens;
                    request.keep_prompt(if as_made {
                        std::sync::Arc::clone(made)
                    } else {
                        std::sync::Arc::new(crate::request::KeptPrompt {
                            preprocessing: made.preprocessing.clone(),
                            reasoning: made.reasoning.clone(),
                            tokens: tokens.clone(),
                            reasoning_open,
                            stable_prefix_tokens,
                            tokenize_wall: made.tokenize_wall,
                        })
                    });
                }
            }
            ServiceClass::Generation => {
                trace.entered(FlowStep::ApplyChatTemplate);
                let model = request.model();
                let said = &mut self.stable_prefix_unmeasured_said;
                let made = make_prompt(
                    template,
                    prompt_encoder,
                    &self.reasoning,
                    request,
                    reads,
                    &mut |note| say_stable_note(said, model, &note),
                )?;
                trace.entered(FlowStep::Tokenize);
                tokens = made.tokens;
                reasoning_open = made.reasoning_open;
                stable_prefix_tokens = made.stable_prefix_tokens;
                // the tokenizer's wall is the encode's alone: the template and the measurement are not tokenization
                tokenize_started = Instant::now()
                    .checked_sub(made.encoded)
                    .unwrap_or_else(Instant::now);
                pictures = self.place_images(request, prompt_encoder, &mut tokens)?;
                request.keep_prompt(std::sync::Arc::new(crate::request::KeptPrompt {
                    preprocessing: preprocessing.clone(),
                    reasoning: self.reasoning.clone(),
                    tokens: tokens.clone(),
                    reasoning_open,
                    stable_prefix_tokens,
                    tokenize_wall: tokenize_started.elapsed(),
                }));
            }
            ServiceClass::Reranking
                if matches!(
                    self.rerank,
                    crate::encoder_model::RerankScoring::Listwise(_)
                ) =>
            {
                // **A listwise reranker reads every document and the query in one prompt**
                // (jina-reranker-v3): one input, rendered by the model's own template; the flow
                // finds the markers in its tokens.
                trace.entered(FlowStep::Tokenize);
                tokenize_started = Instant::now();
                let crate::encoder_model::RerankScoring::Listwise(template) = &self.rerank else {
                    return Err(ServingRefusal::NotAnEncoderRequest {
                        subject: "a listwise reranker with no template",
                    });
                };
                let Some((query, documents)) = request.inputs().split_first() else {
                    return Err(ServingRefusal::RequestFieldMissing { field: "query" });
                };
                if documents.is_empty() {
                    return Err(ServingRefusal::RequestFieldMissing { field: "documents" });
                }
                refuse_more_inputs_than_allowed(documents.len(), "documents")?;
                // **Only what the published `rerank()` scores in one block, untruncated**
                // (TF-P02-079 review L-10): more documents, or a document or query longer than it
                // keeps, would be scored differently from the model's own code, so it is refused.
                if documents.len() > crate::encoder_model::LISTWISE_MAX_DOCUMENTS {
                    return Err(ServingRefusal::RequestFieldOutOfRange {
                        field: "documents",
                        value: documents.len() as f64,
                        lowest: 1.0,
                        highest: crate::encoder_model::LISTWISE_MAX_DOCUMENTS as f64,
                    });
                }
                for (field, text, highest) in std::iter::once((
                    "query",
                    query,
                    crate::encoder_model::LISTWISE_MAX_QUERY_TOKENS,
                ))
                .chain(documents.iter().map(|document| {
                    (
                        "documents",
                        document,
                        crate::encoder_model::LISTWISE_MAX_DOCUMENT_TOKENS,
                    )
                })) {
                    let length = prompt_encoder
                        .encode(&PromptText::content(&template.sanitize(text)))?
                        .len();
                    if length > highest {
                        return Err(ServingRefusal::RequestFieldOutOfRange {
                            field,
                            value: length as f64,
                            lowest: 0.0,
                            highest: highest as f64,
                        });
                    }
                }
                let rendered_bytes = documents
                    .iter()
                    .fold(template.text_bytes(documents.len()), |total, document| {
                        total.saturating_add(document.len())
                    })
                    .saturating_add(query.len().saturating_mul(2));
                if rendered_bytes > crate::encoder_model::RERANK_MAX_RENDERED_BYTES {
                    return Err(ServingRefusal::RequestFieldOutOfRange {
                        field: "documents",
                        value: rendered_bytes as f64,
                        lowest: 1.0,
                        highest: crate::encoder_model::RERANK_MAX_RENDERED_BYTES as f64,
                    });
                }
                let tokens = prompt_encoder.encode(&template.render(query, documents))?;
                refuse_an_input_past_the_window(
                    tokens.len(),
                    text_versions.context_window(),
                    "documents",
                    None,
                )?;
                refuse_more_tokens_than_allowed(0, tokens.len(), "documents")?;
                input_tokens.push(tokens);
            }
            ServiceClass::Reranking
                if matches!(
                    self.rerank,
                    crate::encoder_model::RerankScoring::CrossEncoder(_)
                ) =>
            {
                // **A cross-encoder reads each document beside the query**, so each input is the
                // deployment's template over the pair: the first input is the query and every
                // other one is a document. A request with no document scores nothing and is
                // refused rather than answered with an empty list it did not ask for.
                trace.entered(FlowStep::Tokenize);
                tokenize_started = Instant::now();
                let crate::encoder_model::RerankScoring::CrossEncoder(template) = &self.rerank
                else {
                    return Err(ServingRefusal::NotAnEncoderRequest {
                        subject: "a cross-encoder with no template",
                    });
                };
                let Some((query, documents)) = request.inputs().split_first() else {
                    return Err(ServingRefusal::RequestFieldMissing { field: "query" });
                };
                if documents.is_empty() {
                    return Err(ServingRefusal::RequestFieldMissing { field: "documents" });
                }
                refuse_more_inputs_than_allowed(documents.len(), "documents")?;
                let mut total = 0_usize;
                for (index, document) in documents.iter().enumerate() {
                    // The rendered size is known before rendering, so a pair too large to encode is
                    // refused without building it (slice 2 review M3).
                    let rendered_bytes = template
                        .text_bytes()
                        .saturating_add(query.len())
                        .saturating_add(document.len());
                    if rendered_bytes > crate::encoder_model::RERANK_MAX_RENDERED_BYTES {
                        return Err(ServingRefusal::RequestFieldOutOfRange {
                            field: "documents",
                            value: rendered_bytes as f64,
                            lowest: 1.0,
                            highest: crate::encoder_model::RERANK_MAX_RENDERED_BYTES as f64,
                        });
                    }
                    let tokens = prompt_encoder.encode(&template.render(query, document))?;
                    refuse_an_input_past_the_window(
                        tokens.len(),
                        text_versions.context_window(),
                        "documents",
                        Some(index),
                    )?;
                    total = refuse_more_tokens_than_allowed(total, tokens.len(), "documents")?;
                    input_tokens.push(tokens);
                }
            }
            ServiceClass::TensorGraph => return Err(NOT_TEXT),
            ServiceClass::Embedding | ServiceClass::Reranking => {
                trace.entered(FlowStep::Tokenize);
                tokenize_started = Instant::now();
                refuse_more_inputs_than_allowed(request.inputs().len(), "input")?;
                let mut total = 0_usize;
                for (index, input) in request.inputs().iter().enumerate() {
                    // **An empty input is refused under the field the client sent** (TF-P02-079
                    // Nemotron review L-1): the prompt encoder's own refusal names `messages`,
                    // which is the chat route's field, not this one's.
                    if input.is_empty() {
                        return Err(ServingRefusal::RequestFieldMissing {
                            field: if request.service() == ServiceClass::Embedding {
                                "input"
                            } else {
                                "documents"
                            },
                        });
                    }
                    // A client's input is content: a marker spelled in it is text (see
                    // `PromptEncoder::encode`).
                    let tokens = prompt_encoder.encode(&PromptText::content(input))?;
                    refuse_an_input_past_the_window(
                        tokens.len(),
                        text_versions.context_window(),
                        "input",
                        Some(index),
                    )?;
                    total = refuse_more_tokens_than_allowed(total, tokens.len(), "input")?;
                    input_tokens.push(tokens);
                }
            }
        }
        let tokenize_wall = kept_wall.unwrap_or_else(|| tokenize_started.elapsed());

        // **Every generation request is clamped by the free window** (TF-P02-107). A silent request
        // stands the ceiling in for `max_tokens`; an explicit `max_tokens` is the client's own
        // number. Either one larger than what is left of the window after the prompt would promise
        // positions the model cannot hold, and the step at the window's end was refused `INVALID`
        // after the whole answer was written (a `400`, the work lost). Such a request generates
        // what fits and finishes with `length`. `open_ended` still says whether the body named a
        // number, which the pool's promise rule reads.
        let open_ended = request.service() == ServiceClass::Generation
            && !request
                .overrides()
                .iter()
                .any(|(key, _)| *key == ConfigKey::MaxTokens);
        let max_tokens = if request.service() == ServiceClass::Generation {
            let free = text_versions.context_window().saturating_sub(tokens.len());
            max_tokens.min(u64::try_from(free).unwrap_or(u64::MAX).max(1))
        } else {
            max_tokens
        };

        // **A demanded call**: what its prompt ends in is counted, and handed to the answer's reader as its beginning. The
        // answer ends where the model goes on to a thought about it, and one that is to stand alone where it goes on to
        // another call
        let mut stop_tokens = self.stop_tokens.clone();
        let mut answer_opening = PromptText::new();
        open_answer(template, &self.reasoning, request, &mut answer_opening)?;
        let mut call_opening_tokens = 0;
        if let Some(forced) = request.forced_call() {
            call_opening_tokens = prompt_encoder.encode(&answer_opening)?.len();
            let thought = { self.reasoning.marker() }
                .and_then(|marker| prompt_encoder.token_id_of(marker))
                .filter(|thought| !stop_tokens.contains(thought));
            stop_tokens.extend(thought);
            if forced.alone {
                let further = call_format
                    .further()
                    .and_then(|marker| prompt_encoder.token_id_of(marker))
                    .ok_or_else(|| ServingRefusal::ChatTemplateLacks {
                        field: "parallel_tool_calls".to_owned(),
                        reason: "this model's vocabulary holds no token its next call begins with, so its answer cannot \
                                 be ended behind the first one"
                            .to_owned(),
                    })?;
                if !stop_tokens.contains(&further) {
                    stop_tokens.push(further);
                }
            }
        }

        let mut parameters = GenerationParameters {
            max_tokens: u32::try_from(max_tokens).unwrap_or(u32::MAX),
            temperature: milli_to_unit(temperature),
            top_p: milli_to_unit(top_p),
            top_k: u32::try_from(top_k).unwrap_or(u32::MAX),
            stop: request.stop().to_vec(),
            stop_tokens,
            seed: request.seed().unwrap_or(0),
            max_time_seconds: None,
            response_format: request.response_format().clone(),
        };
        // a greedy request draws nothing and needs no seed
        if !crate::sampling::OrderedSampling::is_greedy(&parameters) {
            parameters.seed = request.drawing_seed()?;
        }

        // The live re-check, before anything is reserved. Chapter 33 puts one before every
        // protected operation, and admission is one.
        self.gate
            .still_authorised(&context, clock, AuthorizedOperationKind::StepCommit, audit)?;

        // Rate limiting and quota, **before** admission. A tenant over its limit never reaches step
        // 8 and never takes a reservation at step 9; `rate_limit_before_admission` proves it by
        // looking at the trace, not at the error.
        let Some(now) = clock.now() else {
            return Err(ServingRefusal::PolicySourceUnreachable {
                subject: "secure time",
            });
        };
        let hold = self.governor.admit(context.tenant(), max_tokens, now)?;

        Ok(PreparedRequest {
            context,
            resolved,
            configuration_snapshot: snapshot,
            configuration,
            preprocessing,
            tokens,
            input_tokens,
            pictures,
            parameters,
            hold,
            reasoning_open,
            reasoning: self.reasoning.beside_stops(request.stop()),
            stable_prefix_tokens,
            answer_opening,
            call_opening_tokens,
            tool_schemas: crate::tool_calls::ToolSchemas::of(
                request.tools(),
                &call_format,
                request.stop(),
            ),
            tokenize_wall,
            open_ended,
        })
    }

    /// Chapter 38.1 from admission to finalization, driven one step at a time.
    ///
    /// **Three calls rather than one loop, since 2026-08-26.** The body used to run steps 7 to 26
    /// end to end inside this function, which is the whole reason the engine served one request:
    /// a request occupied the entry from admission to finalization and nothing could interleave a
    /// second one. The steps are unchanged and in the same order — [`Self::admit_generation`] is
    /// steps 7 to 12, [`InFlightGeneration::decode_step`] is one turn of steps 15 to 23, and
    /// [`Self::finish_generation`] is steps 24 to 26 — so a single request takes exactly the code
    /// it took before, and [`crate::concurrent::ConcurrentServing`] drives the same three calls for
    /// several requests at once.
    #[allow(clippy::too_many_arguments)]
    fn generate<R: FlowRuntime>(
        &mut self,
        request: &ServingRequest,
        prepared: PreparedRequest,
        runtime: &mut R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        transport: &mut dyn OutputTransport,
        timeline: &mut EmissionTimeline,
        trace: ServingTrace,
    ) -> ServingResult<ServingAnswer> {
        let identifier = self.take_request_id()?;
        let splitter = self.splitter_of(&prepared);
        let mut flight =
            self.admit_generation(request, prepared, runtime, trace, identifier, SOLE_SLOT)?;
        // The division happens once, between the flow and whatever the caller handed in, so the
        // single body and the stream of the same run cannot divide it differently. The measuring
        // wrapper stays nearest the flow: what `ADR-0004` point 3 times is the instant the core
        // released a fragment, and dividing it afterwards does not move that instant.
        {
            let mut split = SplittingTransport::around(transport, splitter.clone());
            let mut measured = MeasuringTransport::around(&mut split, timeline);
            flight.begin_generation();
            while flight.is_generating() {
                if flight.decode_step(&mut measured)? == StepProgress::Ended {
                    break;
                }
            }
            flight.close_generation()?;
        }
        let mut answer = self.finish_generation(flight, runtime, clock, audit, timeline)?;
        Self::divide_answer(&mut answer, splitter);
        Ok(answer)
    }

    /// The division of a request's answer, before its first piece: the span this deployment declares, open or not as the
    /// prompt left it, and the functions the request declared.
    pub(crate) fn splitter_of(&self, prepared: &PreparedRequest) -> AnswerSplitter {
        AnswerSplitter::new(
            prepared.reasoning.splitter(prepared.reasoning_open),
            prepared.tool_schemas.reader(),
        )
        .behind(&prepared.answer_opening)
    }

    /// Divides a finished answer into thinking, reply and function calls. The one place that does it, called by the
    /// single-request path above and by the concurrent driver, so `tenta serve` and `tenta run`
    /// cannot divide differently.
    ///
    /// The same rule over the same pieces the deliveries carried, from the same fresh `splitter`, so the single body and the
    /// stream of one run find the same calls and leave the same text. A held tail is thinking where the run stopped before
    /// the model left its reasoning, so such an answer has an empty reply and says so, rather than presenting half a
    /// thought as an answer.
    pub(crate) fn divide_answer(answer: &mut ServingAnswer, mut splitter: AnswerSplitter) {
        let mut divided = SplitAnswer::default();
        for piece in std::mem::take(&mut answer.pieces) {
            divided.join(splitter.push(&piece));
        }
        let ended = answer.stop_reason().is_some_and(StopReason::is_an_end);
        let tail = splitter.finish(ended);
        answer.reasoning_tail = tail.reasoning().to_owned();
        answer.content_tail = tail.content().to_owned();
        answer.calls_in_tail = tail.calls().len();
        divided.join(tail);
        (answer.reasoning, answer.text, answer.tool_calls) = divided.into_parts();
        if !answer.tool_calls.is_empty() {
            answer.text = answer.text.trim().to_owned();
        }
    }

    /// Steps 7 to 12: acceptance, admission, the five reservations, the plan variant and the
    /// prompt's prefill. What comes back is a request **in flight** — admitted, prefilled, and
    /// waiting for its first decode step.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_generation<R: FlowRuntime>(
        &mut self,
        request: &ServingRequest,
        prepared: PreparedRequest,
        runtime: &mut R,
        trace: ServingTrace,
        identifier: RequestId,
        slot: RequestSlotId,
    ) -> ServingResult<InFlightGeneration<R>> {
        let mut flight =
            self.open_generation(request, prepared, runtime, trace, identifier, slot)?;
        // nobody waits beside a lone request: its pictures' room was taken as it opened, and each window runs whole
        while let Some(image) = flight.picture() {
            if runtime.encode_window(slot, image, 0)? {
                flight.picture_written();
            }
        }
        flight.prefill_slice(usize::MAX)?;
        Ok(flight)
    }

    /// Steps 7 to 10 alone: the request is admitted, reserved and planned, and **its prompt is not
    /// yet prefilled**. [`InFlightGeneration::prefill_slice`] writes it, in as many slices as the
    /// caller wants, before the first decode step; [`Self::admit_generation`] is this followed by
    /// one slice of the whole prompt.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_generation<R: FlowRuntime>(
        &mut self,
        request: &ServingRequest,
        prepared: PreparedRequest,
        runtime: &mut R,
        trace: ServingTrace,
        identifier: RequestId,
        slot: RequestSlotId,
    ) -> ServingResult<InFlightGeneration<R>> {
        let PreparedRequest {
            context,
            resolved,
            configuration,
            configuration_snapshot,
            tokens,
            parameters,
            hold,
            tokenize_wall,
            open_ended,
            pictures,
            stable_prefix_tokens,
            call_opening_tokens,
            ..
        } = prepared;
        let seed =
            (!crate::sampling::OrderedSampling::is_greedy(&parameters)).then_some(parameters.seed);
        let mut overhead = HostOverheadLedger::new();
        // Step 8's grant, read off the hold before it is settled: how long this request's
        // operations stay authorised. There is no fallback — a tenant with no policy record never
        // reached this line, because the governor refused it above.
        let authorization_horizon_seconds = hold.authorization_horizon_seconds();
        // The one machine of this request's `SecurityContextId`, from the entry that owns it. Not a
        // machine made here: the flow gets a second handle on the entry's, so this request's
        // admissions and any concurrent request's revocations of the same context share one order.
        let authority = self.gate.authority_for(context.id())?;

        // Steps 1, 2, 3 and 6, performed by `AcceptedRequest::accept`: the scope check, the
        // ownership check against every named resource, the parameter validation and the semantic
        // fingerprint. Steps 4 and 5 are already done, above, which is why this takes tokens.
        let accepted = AcceptedRequest::accept(
            identifier,
            context.clone(),
            parameters,
            request.window_policy(),
            resolved.versions.text()?.clone(),
            &resolved.requested_resources(),
            &tokens,
        )?;

        // Steps 7, 8 and 9 happen inside the runtime's `open`: the cache lookup, the admission with
        // the durability class pinned in the store, and all five reservations.
        let scheduler_tick = Instant::now();
        let plan = FlowPlan {
            context: context.id(),
            tenant: context.tenant(),
            accepted,
            authority,
            authorization_horizon_seconds,
            durability: durability_of(&configuration)?,
            slot,
            open_ended,
            stable_prefix_tokens,
            call_opening_tokens,
            prefill_chunk_tokens: usize::try_from(
                configuration
                    .hardware(ConfigKey::PrefillChunkTokens)?
                    .value(),
            )
            .unwrap_or(usize::MAX),
            memory_bytes: configuration
                .state(ConfigKey::MemoryReservationBytes)?
                .value(),
            device_budget_units: configuration
                .hardware(ConfigKey::DeviceBudgetUnits)?
                .value(),
            state_block_bytes: configuration.state(ConfigKey::StateBlockBytes)?.value(),
        };
        // **A pool that cannot promise the blocks now gives the grant back** (TF-P02-026): the
        // server keeps such a request waiting and admits it again once blocks are free, so the
        // refused attempt must not count against the tenant's window a second time.
        //
        // **The tower's seat is readied first** (ADR-0065 §5): images the tower could never hold are refused here where
        // nobody else's stand in its pool, and beside others' they take their room at their first window. A refusal has
        // taken nothing but what the caller's `release_images` gives back. The windows themselves are the first part of
        // the prompt ([`InFlightGeneration::picture`]), so a request the key/value pool turns away below has run none.
        if let Some(own) = &pictures {
            runtime.take_images(slot, &own.images)?;
        }
        let mut flow = match runtime.open(plan) {
            Ok(flow) => flow,
            // **A prefetch from the disk tier gives the grant back too** (ADR-0054): the request
            // waits at the head of its model's queue and is admitted again once the read landed.
            Err(
                refusal @ (ServingRefusal::KvPoolExhausted { .. }
                | ServingRefusal::PrefixPrefetching { .. }
                | ServingRefusal::PrefixLeaderPrefilling { .. }
                | ServingRefusal::SideTableComing { .. }
                | ServingRefusal::TierRoomComing { .. }),
            ) => {
                self.governor.refund(hold);
                return Err(refusal);
            }
            Err(refusal) => return Err(refusal),
        };
        // Step 10.
        flow.choose_plan(&runtime.plan_variants())?;
        overhead.add(HostOverheadPart::SchedulerTick, scheduler_tick.elapsed());
        request.pictures_seated();

        Ok(InFlightGeneration {
            identifier,
            slot,
            context,
            hold,
            seed,
            configuration_snapshot,
            trace,
            flow,
            overhead,
            tokenize_wall,
            pictures,
            pictures_read: 0,
            prefill_started: None,
            prefill_wall: Duration::ZERO,
            prefilled_tokens: 0,
            generation_started: None,
            generation_wall: Duration::ZERO,
            emission_spent: Duration::ZERO,
            capacity_short: None,
            capacity_stop: None,
            capacity_refusal: None,
        })
    }

    /// Steps 24, 25 and 26: the last live re-check, finalization, and the answer.
    pub(crate) fn finish_generation<R: FlowRuntime>(
        &mut self,
        flight: InFlightGeneration<R>,
        runtime: &R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        timeline: &mut EmissionTimeline,
    ) -> ServingResult<ServingAnswer> {
        let InFlightGeneration {
            identifier,
            slot,
            context,
            hold,
            seed,
            configuration_snapshot,
            mut trace,
            mut flow,
            mut overhead,
            tokenize_wall,
            prefill_wall,
            prefilled_tokens,
            generation_wall,
            emission_spent,
            capacity_stop,
            ..
        } = flight;
        overhead.add(HostOverheadPart::Emission, emission_spent);

        // How many tokens each decode commit accepted, read off the flow rather than counted here.
        // `ADR-0005` point 2 requires this distribution beside any percentile of inter-token
        // latency, because one commit that released four fragments contributed four intervals.
        for accepted in flow.accepted_per_commit() {
            timeline.committed(*accepted);
        }

        // What ran the steps, asked of the runtime after they ran. A runtime with nothing under it
        // answers `None`, and that answer is what keeps the production measured path out of reach
        // of a cell taken with no device.
        //
        // The attestation is consumed here and only its identity travels on. `ServingAnswer` has no
        // public constructor, so the field below can only have come from this line; handing the
        // attestation itself out would make it a permission a caller could keep and re-present from
        // a runtime that ran a script, which is the shape of the defect this whole change closes.
        let executing_device = runtime.attested_device().map(|attested| attested.device());

        // The live re-check before finalization: chapter 33 requires one before every dispatch, and
        // `RequestFlow::dispatch_outbox` does its own. This one is the entry's, and it is what stops
        // a revoked request from being accounted for as a served one.
        self.gate.still_authorised(
            &context,
            clock,
            AuthorizedOperationKind::OutboxDispatch,
            audit,
        )?;

        // Steps 24, 25 and 26.
        let accounting = flow.finish()?;
        let generated_tokens = accounting.generated_tokens();
        let prompt_tokens = accounting.prompt_tokens();
        let commits = accounting.commits();
        let tokens = flow.generated().to_vec();
        trace.merge(flow.trace());

        let pieces: Vec<String> = flow
            .committed_output()?
            .into_iter()
            .map(|(_, fragment)| fragment)
            .collect();

        // The quota is settled with what was actually generated, so a request that stopped early
        // does not spend a budget it never used.
        self.governor
            .settle(hold, u64::try_from(generated_tokens).unwrap_or(u64::MAX));

        let answer = ServingAnswer {
            request: identifier,
            slot,
            text: pieces.concat(),
            pieces,
            reasoning: String::new(),
            reasoning_tail: String::new(),
            tool_calls: Vec::new(),
            calls_in_tail: 0,
            content_tail: String::new(),
            prompt_tokens,
            reused_prefix_tokens: flow.reusable_prefix(),
            prefilled_tokens,
            generated_tokens,
            tokens,
            commits,
            trace,
            timeline: timeline.clone(),
            overhead,
            configuration: configuration_snapshot,
            measurement_point: SERVING_EMISSION_POINT,
            tokenize_wall,
            prefill_wall,
            generation_wall,
            executing_device,
            // Step 21's bytes come from the flow's own detokenizer, which is the one buffer
            // that holds a half-arrived character on this path. Read after `finish`, because a
            // run's last step is what puts the last of them there.
            seed,
            speculation: None,
            // Only a run the pool actually cut short carries the reason: a request that ended on
            // its own before the lowered budget was reached ended for its own.
            capacity_stop: capacity_stop
                .filter(|_| matches!(flow.detokenizer().stopped(), Some(StopReason::TokenBudget))),
            // Read off the same detokenizer, in the same place, after the same `finish`: the two
            // facts belong to one buffer and a run that read them at different instants could
            // report bytes from one state of it and a reason from another.
            stop_reason: flow.detokenizer().stopped().cloned(),
            // Closed by `serve`, which is where the entry ends. Zero here would be a measurement;
            // this is a value that has not been taken yet and is overwritten before the answer
            // leaves the entry.
            entry_wall: Duration::ZERO,
        };
        crate::ended_requests::free_beside_the_rounds(flow.into_history());
        Ok(answer)
    }

    /// Chapter 38.2: the encoder flow, with no decode loop and no state budget.
    ///
    /// One request is a round of one: the same code as [`Self::finish_next_encode`], so a request's
    /// answer does not depend on whether others rode with it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode<E: EncoderModel, C: EmbeddingResultCache>(
        &mut self,
        request: &ServingRequest,
        prepared: PreparedRequest,
        encoder: &mut E,
        results: &mut C,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        timeline: &mut EmissionTimeline,
        trace: ServingTrace,
    ) -> ServingResult<EncoderAnswer> {
        let job = EncodeJob {
            request,
            prepared,
            trace,
            timeline: timeline.clone(),
        };
        let staged = self.stage_encode(job, &*encoder, results)?;
        let mut round = EncodeRound::new(vec![staged]);
        self.finish_next_encode(&mut round, encoder, results, clock, audit)
            .unwrap_or(Err(ServingRefusal::PortNotInstalled {
                port: "an answer the encoder flow produced",
            }))
    }

    /// **Steps 5 to 7 of one prepared encoder request** (TF-P02-105): its fingerprints and cache
    /// lookups, with nothing run on the device. The staged request is closed by
    /// [`Self::finish_next_encode`], alone or in an [`EncodeRound`] with others of its model.
    pub(crate) fn stage_encode<'r, E: EncoderModel, C: EmbeddingResultCache>(
        &mut self,
        job: EncodeJob<'r>,
        encoder: &E,
        results: &mut C,
    ) -> ServingResult<StagedEncode<'r>> {
        let EncodeJob {
            request,
            prepared,
            mut trace,
            timeline,
        } = job;
        let PreparedRequest {
            context,
            resolved,
            preprocessing,
            input_tokens,
            hold,
            ..
        } = prepared;
        let identifier = self.take_request_id()?;
        let flow = crate::encode::begin_encoder_flow(
            request,
            &context,
            &resolved,
            &input_tokens,
            &preprocessing,
            &self.rerank,
            encoder,
            results,
            &mut trace,
        )?;
        Ok(StagedEncode {
            request,
            context,
            resolved,
            preprocessing,
            input_tokens,
            hold,
            trace,
            timeline,
            identifier,
            flow,
            vectors: None,
        })
    }

    /// **The next answer of a round of staged encoder requests of one model, their forward passes
    /// shared** (TF-P02-105): the inputs the cache did not answer go through as few calls of the
    /// encode word as the bounds allow ([`EncodeRound::new`] cuts them), and each request finishes
    /// alone as soon as the call holding its missed inputs has run. Each input is answered bit for
    /// bit as the word answers it alone, so a request's answer is the same alone and inside any
    /// round; only the time of the answer depends on its place in the round.
    ///
    /// The answers come in the staged requests' order, one a call, each its own result; `None` once
    /// every request of the round is answered. The caller hands each answer to its client before it
    /// asks for the next, so a request waits only for the calls up to its own, never for the
    /// round's last. A shared pass that fails is run again one request at a time, so the request at
    /// fault is the one that is refused. A listwise request has its own word and runs at its turn.
    pub(crate) fn finish_next_encode<E: EncoderModel, C: EmbeddingResultCache>(
        &mut self,
        round: &mut EncodeRound<'_>,
        encoder: &mut E,
        results: &mut C,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> Option<ServingResult<EncoderAnswer>> {
        let at = round.next;
        // Step 8, shared: the call holding this request's missed inputs, run at the first of its
        // members the round reaches (its lowest, so every member is still staged).
        if let Some(group) = round.group_of.get(at).copied().flatten() {
            round.run_group(group, encoder);
        }
        let one = round.staged.get_mut(at)?.take()?;
        round.next += 1;
        Some(self.close_encode(one, encoder, results, clock, audit))
    }

    /// Steps 9 to 11 of one staged request whose forward pass has run, then the entry's own close.
    fn close_encode<E: EncoderModel, C: EmbeddingResultCache>(
        &mut self,
        one: StagedEncode<'_>,
        encoder: &mut E,
        results: &mut C,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<EncoderAnswer> {
        let StagedEncode {
            request,
            context,
            resolved,
            preprocessing,
            input_tokens,
            hold,
            mut trace,
            mut timeline,
            identifier,
            flow,
            vectors,
        } = one;
        let outcome = match flow {
            crate::encode::EncoderFlow::Listwise => crate::encode::run_encoder_flow(
                request,
                &context,
                &resolved,
                &input_tokens,
                &preprocessing,
                &self.rerank,
                encoder,
                results,
                &mut trace,
                &mut timeline,
            ),
            crate::encode::EncoderFlow::Pointwise(flow) => vectors
                .unwrap_or_else(|| Ok(Vec::new()))
                .and_then(|vectors| {
                    crate::encode::finish_encoder_flow(
                        flow,
                        request,
                        &input_tokens,
                        vectors,
                        results,
                        &mut trace,
                        &mut timeline,
                    )
                }),
        }?;
        self.gate.still_authorised(
            &context,
            clock,
            AuthorizedOperationKind::OutboxDispatch,
            audit,
        )?;
        self.governor.settle(hold, 0);
        Ok(EncoderAnswer {
            request: identifier,
            outcome,
            trace,
            timeline,
            // No point is defined for chapter 38.2. See `EncoderAnswer::measurement_point`.
            measurement_point: None,
        })
    }

    /// The next request identifier. Refuses rather than wrapping: a reused identifier is a reused
    /// cache key, a reused slot key and a reused outbox key.
    pub(crate) fn take_request_id(&mut self) -> ServingResult<RequestId> {
        let identifier = RequestId::new(self.next_request).map_err(|error| {
            ServingRefusal::Authorization(tenta_security::SecurityRefusal::Core(error))
        })?;
        self.next_request =
            self.next_request
                .checked_add(1)
                .ok_or(ServingRefusal::ConfigurationValueMissing {
                    key: "request identifier space",
                })?;
        Ok(identifier)
    }
}

/// Refuses an encoder request carrying more inputs than one request may (slice 2 review M3).
fn refuse_more_inputs_than_allowed(count: usize, field: &'static str) -> ServingResult<()> {
    if count > crate::encoder_model::ENCODER_MAX_INPUTS {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field,
            value: count as f64,
            lowest: 1.0,
            highest: crate::encoder_model::ENCODER_MAX_INPUTS as f64,
        });
    }
    Ok(())
}

/// **Refuses an encoder input longer than the window its model answers inside, by name**
/// (TF-P02-079 review MEDIUM-1), before the encode word: the word answers a bare `INVALID` for it,
/// which reached a client as `500 internal refusal`. `window` is the pinned window, which the
/// composition holds to what the model's workspace serves — one pass of a bidirectional encoder.
/// The whole request is refused, a reranker's too, naming the first input past the window.
fn refuse_an_input_past_the_window(
    tokens: usize,
    window: usize,
    field: &'static str,
    index: Option<usize>,
) -> ServingResult<()> {
    if tokens > window {
        return Err(ServingRefusal::EncoderInputPastWindow {
            field,
            index,
            tokens,
            window,
        });
    }
    Ok(())
}

/// Adds one input's tokens to a request's running total, refusing past the request bound before the
/// next input is tokenized (slice 2 review M3).
fn refuse_more_tokens_than_allowed(
    total: usize,
    tokens: usize,
    field: &'static str,
) -> ServingResult<usize> {
    let total = total.saturating_add(tokens);
    if total > crate::encoder_model::ENCODER_MAX_REQUEST_TOKENS {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field,
            value: total as f64,
            lowest: 1.0,
            highest: crate::encoder_model::ENCODER_MAX_REQUEST_TOKENS as f64,
        });
    }
    Ok(total)
}

/// **One encoder request between its lookup and its close** inside an [`EncodeRound`]: what steps
/// 1 to 7 left, and the vectors the shared forward pass answered for its missed inputs.
pub struct StagedEncode<'r> {
    request: &'r ServingRequest,
    context: SecurityContext,
    resolved: crate::ports::ResolvedModel,
    preprocessing: PreprocessingVersions,
    input_tokens: Vec<Vec<u32>>,
    hold: crate::quota::AdmissionHold,
    trace: ServingTrace,
    timeline: EmissionTimeline,
    identifier: RequestId,
    flow: crate::encode::EncoderFlow,
    vectors: Option<ServingResult<Vec<Vec<f32>>>>,
}

impl StagedEncode<'_> {
    /// How many inputs and tokens this request owes the shared pass of `cross_encoder`'s kind;
    /// `(0, 0)` for a request of the other kind, one the cache answered whole, or a listwise one.
    fn missed_demand(&self, cross_encoder: bool) -> (usize, usize) {
        match &self.flow {
            crate::encode::EncoderFlow::Pointwise(flow)
                if flow.cross_encoder() == cross_encoder =>
            {
                let rows = flow.missed(&self.input_tokens);
                (rows.len(), rows.iter().map(|row| row.len()).sum())
            }
            crate::encode::EncoderFlow::Pointwise(_) | crate::encode::EncoderFlow::Listwise => {
                (0, 0)
            }
        }
    }

    /// **The tokens this request still owes a forward pass**: what the cache did not answer.
    #[must_use]
    pub fn missed_tokens(&self) -> usize {
        let (pooled, scored) = (self.missed_demand(false), self.missed_demand(true));
        pooled.1.saturating_add(scored.1)
    }

    /// **The rows requests of this model share in one forward pass**: the model's window, which
    /// one pass of its workspace holds, and no more than
    /// [`crate::encoder_model::ENCODER_SHARED_PASS_ROWS`]. Past it a larger group adds waiting to
    /// every request in it and takes no work off the device.
    #[must_use]
    pub fn pass_rows(&self) -> usize {
        self.resolved.versions.text().map_or(
            crate::encoder_model::ENCODER_SHARED_PASS_ROWS,
            |versions| {
                versions
                    .context_window()
                    .min(crate::encoder_model::ENCODER_SHARED_PASS_ROWS)
            },
        )
    }

    fn rows(&self) -> Vec<&[u32]> {
        match &self.flow {
            crate::encode::EncoderFlow::Pointwise(flow) => flow.missed(&self.input_tokens),
            crate::encode::EncoderFlow::Listwise => Vec::new(),
        }
    }

    /// **One forward pass for the whole group**, its vectors dealt back to the members in order.
    /// A group of one, or a shared pass that failed or answered another number of vectors, runs
    /// each member's own pass instead, so the request at fault is the one that is refused.
    fn run_group<E: EncoderModel>(group: &mut [&mut Self], encoder: &mut E, cross_encoder: bool) {
        let shared: Vec<&[u32]> = group.iter().flat_map(|member| member.rows()).collect();
        let answered = if group.len() > 1 {
            crate::encode::forward_pass(encoder, cross_encoder, &shared)
                .ok()
                .filter(|vectors| vectors.len() == shared.len())
        } else {
            None
        };
        let mut answered = answered.map(Vec::into_iter);
        let dealt: Vec<ServingResult<Vec<Vec<f32>>>> = group
            .iter()
            .map(|member| {
                let rows = member.rows();
                match answered.as_mut() {
                    Some(vectors) => Ok(vectors.by_ref().take(rows.len()).collect()),
                    None => crate::encode::forward_pass(encoder, cross_encoder, &rows),
                }
            })
            .collect();
        for (member, vectors) in group.iter_mut().zip(dealt) {
            member.vectors = Some(vectors);
        }
    }
}

/// **Staged encoder requests of one model, answered one at a time as their shared forward passes
/// run** (TF-P02-105): [`ServingEntry::finish_next_encode`] gives the next answer. The calls are
/// cut once, here, in request order; a call runs when the round reaches the first request it
/// holds, so the answers come first in, first out, and a request never waits for a call past its
/// own.
///
/// **A round is drained to its end**: each request's admission hold is settled by its own answer,
/// and a round dropped half drained would leave the rest of its holds unsettled.
pub struct EncodeRound<'r> {
    /// The staged requests in their order; a request leaves when it is answered.
    staged: Vec<Option<StagedEncode<'r>>>,
    /// The calls of the encode word: their kind, their members in request order, whether they ran.
    groups: Vec<EncodeGroup>,
    /// The call holding each request's missed inputs; `None` for a request that owes none.
    group_of: Vec<Option<usize>>,
    /// The next request to answer.
    next: usize,
}

/// One call of the encode word inside an [`EncodeRound`].
struct EncodeGroup {
    cross_encoder: bool,
    members: Vec<usize>,
    ran: bool,
}

impl<'r> EncodeRound<'r> {
    /// **Cuts the staged requests' missed inputs into calls**: of each kind, pooled or scored, in
    /// request order, at most [`crate::encoder_model::ENCODER_MAX_INPUTS`] inputs, the word's own
    /// bound, and [`StagedEncode::pass_rows`] rows a call. A request's inputs are never split
    /// across calls.
    #[must_use]
    pub fn new(staged: Vec<StagedEncode<'r>>) -> Self {
        let mut groups = Vec::new();
        let mut group_of = vec![None; staged.len()];
        for cross_encoder in [false, true] {
            let mut members: Vec<usize> = Vec::new();
            let (mut inputs, mut tokens) = (0_usize, 0_usize);
            for (at, item) in staged.iter().enumerate() {
                let (rows, row_tokens) = item.missed_demand(cross_encoder);
                if rows == 0 {
                    continue;
                }
                if !members.is_empty()
                    && (inputs + rows > crate::encoder_model::ENCODER_MAX_INPUTS
                        || tokens + row_tokens > item.pass_rows())
                {
                    groups.push(EncodeGroup {
                        cross_encoder,
                        members: std::mem::take(&mut members),
                        ran: false,
                    });
                    (inputs, tokens) = (0, 0);
                }
                inputs += rows;
                tokens += row_tokens;
                if let Some(slot) = group_of.get_mut(at) {
                    *slot = Some(groups.len());
                }
                members.push(at);
            }
            if !members.is_empty() {
                groups.push(EncodeGroup {
                    cross_encoder,
                    members,
                    ran: false,
                });
            }
        }
        Self {
            staged: staged.into_iter().map(Some).collect(),
            groups,
            group_of,
            next: 0,
        }
    }

    /// Runs call `group` once; a call that ran already is left alone.
    fn run_group<E: EncoderModel>(&mut self, group: usize, encoder: &mut E) {
        let Some(call) = self.groups.get_mut(group) else {
            return;
        };
        if call.ran {
            return;
        }
        call.ran = true;
        let (cross_encoder, members) = (call.cross_encoder, &call.members);
        let mut riders: Vec<&mut StagedEncode<'r>> = self
            .staged
            .iter_mut()
            .enumerate()
            .filter(|(at, _)| members.binary_search(at).is_ok())
            .filter_map(|(_, one)| one.as_mut())
            .collect();
        StagedEncode::run_group(&mut riders, encoder, cross_encoder);
    }
}

/// **One prepared encoder request for an [`EncodeRound`]**: the request, what steps 1
/// to 6 produced, and the trace and timeline it has so far.
pub(crate) struct EncodeJob<'r> {
    pub(crate) request: &'r ServingRequest,
    pub(crate) prepared: PreparedRequest,
    pub(crate) trace: ServingTrace,
    pub(crate) timeline: EmissionTimeline,
}

/// A generation request's prompt as steps 4 and 5 made it ([`make_prompt`]).
pub(crate) struct MadePrompt {
    pub(crate) tokens: Vec<u32>,
    /// Whether the rendered prompt leaves the declared reasoning span open.
    pub(crate) reasoning_open: bool,
    /// The prompt's stable prefix ([`stable_prefix_of`]), where it was measured and has a figure.
    pub(crate) stable_prefix_tokens: Option<usize>,
    /// The encode's own wall clock: the template and the measurement are not tokenization.
    pub(crate) encoded: Duration,
}

/// What measuring a prompt's stable prefix met instead of a figure. **A failure while measuring is no figure, never a
/// refusal** (the review of b4f0ed8bc: a template that raises without its generation prompt, or a sandbox budget the
/// second rendering trips, refused a request that would have been served, for a figure that only places a hint).
#[derive(Debug)]
pub(crate) enum StableNote {
    /// The third rendering (the conversation and one more user turn) was refused: the plain one is measured alone.
    FollowingUserTurn(ServingRefusal),
    /// The plain rendering was refused: no figure.
    NotMeasured(ServingRefusal),
}

/// **Says on stderr what measuring `model`'s stable prefix met**, once a model and kind (`said`): a template that
/// refuses a rendering refuses it for every request.
fn say_stable_note(said: &mut std::collections::BTreeSet<String>, model: &str, note: &StableNote) {
    match note {
        StableNote::FollowingUserTurn(refusal) => {
            if said.insert(format!("{model} a following user turn")) {
                eprintln!(
                    "tenta stable_prefix=plain model={model} reason=a-following-user-turn-not-rendered refusal={refusal:?}"
                );
            }
        }
        StableNote::NotMeasured(refusal) => {
            if said.insert(model.to_owned()) {
                eprintln!(
                    "tenta stable_prefix=none model={model} reason=not-measured refusal={refusal:?}"
                );
            }
        }
    }
}

/// **What `request`'s prompt writes of its answer**, added to `prompt`: the call it demands; or, where it asks for no
/// thinking and the template has nothing to say so by, the header of a reply ([`crate::reasoning::ReasoningSpan::reply_opening`]).
/// Beside declared functions no reply is begun: the model names a function in that very place.
fn open_answer(
    template: &dyn crate::ports::ChatTemplateRenderer,
    reasoning: &crate::reasoning::ReasoningSpan,
    request: &ServingRequest,
    prompt: &mut PromptText,
) -> ServingResult<()> {
    if let Some(forced) = request.forced_call() {
        return template.call_format().open(forced, prompt);
    }
    if request.tools().is_empty() && template.closes_the_thought(&request.render_context()) {
        prompt.push_markup(&reasoning.reply_opening());
    }
    Ok(())
}

/// **Steps 4 and 5 of a generation request**: `request`'s conversation rendered by `template`, whether it leaves
/// `reasoning` open, its encoding by `encoder` and, where `measure`, its stable prefix ([`stable_prefix_of`]), each
/// refusal met while measuring handed to `noted`. One function for the loop's preparation and a gatherer's
/// ([`crate::gathered_prompt::make_ahead`]), so the two make the same prompt.
pub(crate) fn make_prompt(
    template: &dyn crate::ports::ChatTemplateRenderer,
    encoder: &dyn crate::ports::PromptEncoder,
    reasoning: &crate::reasoning::ReasoningSpan,
    request: &ServingRequest,
    measure: bool,
    noted: &mut dyn FnMut(StableNote),
) -> ServingResult<MadePrompt> {
    let context = request.render_context();
    let mut rendered = template.render_with(request.turns(), &context)?;
    // Measured rather than assumed: a declared span divides this request's answer only if the prompt this request
    // actually sent ends inside one. A template that wrote no opener — `--chat-template none`, a completion, a model
    // that does not think — is not divided, and the reply is whole.
    let mut reasoning_open = reasoning.opened_by(&rendered);
    if request.forced_call().is_some() || template.closes_the_thought(&context) {
        // a demanded call is made without thinking, and so is an answer whose template has no other way to say it: no
        // thought is open before it
        rendered.push_markup(&reasoning.closing(&rendered));
        reasoning_open = false;
    }
    open_answer(template, reasoning, request, &mut rendered)?;
    let encode_started = Instant::now();
    let tokens = encoder.encode(&rendered)?;
    let encoded = encode_started.elapsed();
    let mut stable_prefix_tokens = None;
    if measure {
        // **where the conversation's last turn is not a user's** (a tool's result, an assistant turn), a third
        // rendering: the conversation and one more user turn. A template may render the turns after the last user
        // query otherwise than it will once a later user turn exists (Qwen3.5 0.8B keeps their empty reasoning block
        // only until then), so what a following USER turn shares is shorter than the plain rendering by the whole
        // agentic tail. The stable text is what the prompt shares with BOTH. **The choice it makes**: for an agent's
        // next step, which adds no user turn and would share the plain rendering whole, the cut is placed further
        // back than that step needs; the price of being right when a user turn follows. A plain chat (its last turn
        // a user's) pays nothing more. A third rendering the template refuses (some refuse a user turn after a user
        // turn's place, or an empty one) leaves the plain one alone.
        let follow_up = request
            .turns()
            .last()
            .filter(|turn| turn.role != "user")
            .and_then(|_| {
                let mut turns = request.turns().to_vec();
                turns.push(crate::ports::PromptTurn::of("user", ""));
                match template.render_without_generation_prompt(&turns, &context) {
                    Ok(rendering) => rendering,
                    Err(refusal) => {
                        noted(StableNote::FollowingUserTurn(refusal));
                        None
                    }
                }
            });
        let measured = template
            .render_without_generation_prompt(request.turns(), &context)
            .map(|plain| {
                plain.and_then(|plain| {
                    let mut against = vec![&plain];
                    against.extend(follow_up.as_ref());
                    stable_prefix_of(encoder, &rendered, &against, &tokens)
                })
            });
        match measured {
            Ok(stable) => stable_prefix_tokens = stable,
            Err(refusal) => noted(StableNote::NotMeasured(refusal)),
        }
    }
    Ok(MadePrompt {
        tokens,
        reasoning_open,
        stable_prefix_tokens,
        encoded,
    })
}

/// **How many of a prompt's first tokens a following turn's prompt begins with**, measured against the template's
/// own other renderings of the same conversation (`against`: without its generation prompt, and for a conversation
/// whose last turn is not a user's the same with one more user turn); never by searching the text or the tokens
/// for a marker (a client's text is never parsed for the model's markers, ADR-0051).
///
/// The stable TEXT is what the prompt shares with every one of them ([`stable_text_of`]): it leaves out the
/// generation prompt (on a Qwen chat the empty think block a later turn's history does not carry), an
/// end-of-sequence a template appends only when it does not continue, and whatever a template renders otherwise
/// once a later user turn exists. Measured on the four declared templates the suite carries
/// (`a_following_turn_begins_with_this_turns_stable_prefix`).
///
/// In TOKENS it is a checked identity, not a second encoding: the encoder walks the prompt's own tokens through
/// its decoder, holds every decoded piece to the rendered bytes at its place, and answers how many tokens END at
/// or under the stable text's end ([`crate::ports::PromptEncoder::tokens_ending_within`], [`tokens_within`]). A
/// token that straddles the end (two renderings can part inside a marker: Qwen3.5's `<think>` against
/// `<tool_call>` share `<t`) is simply not counted. Where the walk cannot be held to the text (a vocabulary that
/// normalises what it reads, an encoder that cannot decode) there is no figure, and the request makes no cut.
/// Cost: one decode pass over the prompt's tokens up to the boundary, paid only where the figure is read.
///
/// **A figure that is wrong costs a hit, never a bit**: it only places a prompt's end cut, which is valid wherever
/// it lies, and a snapshot is attached only where the prompt's own token chain matches. The next turn's own
/// tokenization may still merge across the boundary: that turn then misses there.
pub(crate) fn stable_prefix_of(
    encoder: &dyn crate::ports::PromptEncoder,
    rendered: &PromptText,
    against: &[&PromptText],
    tokens: &[u32],
) -> Option<usize> {
    let text = rendered.as_str();
    let others: Vec<&str> = against.iter().map(|other| other.as_str()).collect();
    // the whole prompt stable goes through the walk as well: an encoder that cannot hold its tokens to the text
    // has no figure there either
    encoder.tokens_ending_within(tokens, text, stable_text_of(text, &others))
}

/// One token as an encoder's decoder gives it back, for [`tokens_within`].
#[derive(Clone, Debug)]
pub(crate) struct DecodedToken {
    /// The bytes the decoder released at this token (none while it holds an unfinished character back).
    pub(crate) piece: String,
    /// Whether the token ended on a whole character: one that began a character the decoder still holds has not
    /// ended anywhere yet.
    pub(crate) whole: bool,
    /// Whether the token is a marker (a control or user-defined entry), not text.
    pub(crate) marker: bool,
}

/// **How many of the tokens whose decoded pieces are `pieces` end at or under `bytes` of `text`**, or `None` where
/// the pieces are not the text: the walk every encoder's [`crate::ports::PromptEncoder::tokens_ending_within`]
/// is. `None` in `pieces` is a token the decoder refuses.
///
/// Every piece is held to the text at its offset and the walk stops at the first difference. Two things are the
/// encoder's own and are undone, never guessed from the text:
///
/// - **The space prefix, where the encoder states it** (`prefixes`: a SentencePiece vocabulary that declares
///   `add_space_prefix` puts ONE space before each text fragment that opens the text or follows a marker, measured
///   on Bielik 7B's own file: with it left in, every ChatML fragment differed and the walk answered nothing). The
///   walk removes EXACTLY one leading space from the first text piece of each such fragment, and a piece there
///   that does not begin with a space is a difference. This is the encoder's exact inverse, not a tolerance: a
///   fragment that really begins with a space decodes with two and matches once one is removed. Where the encoder
///   states nothing, no space is ever removed.
/// - **One opening token**: one MARKER among the first two tokens spelling nothing of the text (a
///   beginning-of-sequence token the encoder opened with, beside one the template may have written itself). A
///   text piece is never passed this way.
///
/// **Known cases that answer a figure a token long, a hit lost and never a bit**: a vocabulary entry of an empty
/// spelling standing exactly at the boundary is counted. And the stable TEXT itself is too long where a template
/// skips a user message of no content: its third rendering is then the plain one ([`stable_prefix_of`]).
pub(crate) fn tokens_within(
    pieces: impl Iterator<Item = Option<DecodedToken>>,
    text: &str,
    bytes: usize,
    prefixes: bool,
) -> Option<usize> {
    let (mut offset, mut count) = (0_usize, 0_usize);
    let mut opened = false;
    // the next text piece opens a fragment: the text's start, and after every marker
    let mut fragment_opens = true;
    for (index, token) in pieces.enumerate() {
        let DecodedToken {
            piece,
            whole,
            marker,
        } = token?;
        if marker {
            fragment_opens = true;
        }
        // a token that is nothing but the removed prefix belongs to the fragment it opens: it has put no byte of
        // the text behind it, so it is not counted as ended here (the token after it counts both)
        let mut only_the_prefix = false;
        if !piece.is_empty() {
            let rest = text.get(offset..)?;
            let held = if !marker && prefixes && fragment_opens {
                only_the_prefix = piece == " ";
                piece.strip_prefix(' ')
            } else {
                Some(piece.as_str())
            };
            if !marker {
                fragment_opens = false;
            }
            match held {
                Some(held) if rest.starts_with(held) => offset += held.len(),
                _ if marker && index <= 1 && !opened => opened = true,
                _ => return None,
            }
        }
        if offset > bytes {
            return Some(count);
        }
        if whole && !only_the_prefix {
            count = index + 1;
        }
    }
    (offset >= bytes).then_some(count)
}

/// **How many of a rendering's first bytes every one of `others` begins with**, on a character boundary: the
/// stable text of a prompt against its other renderings ([`stable_prefix_of`]). All of it for no other rendering.
pub(crate) fn stable_text_of(rendered: &str, others: &[&str]) -> usize {
    let mut shared = others
        .iter()
        .map(|other| {
            rendered
                .bytes()
                .zip(other.bytes())
                .take_while(|(ours, theirs)| ours == theirs)
                .count()
        })
        .min()
        .unwrap_or(rendered.len());
    while !rendered.is_char_boundary(shared) {
        shared -= 1;
    }
    shared
}

/// Everything steps 1 to 6 produced, before the two flows diverge.
pub(crate) struct PreparedRequest {
    context: SecurityContext,
    resolved: crate::ports::ResolvedModel,
    configuration: ServingConfiguration,
    configuration_snapshot: Vec<ConfigValueSnapshot>,
    preprocessing: PreprocessingVersions,
    /// The generation flow's prompt: the conversation, rendered and tokenized.
    tokens: Vec<u32>,
    /// The encoder flow's inputs, tokenized one at a time. Empty for a generation request, and the
    /// generation prompt is empty for an encoder one — the two are different inputs and sharing a
    /// field would let one flow read the other's.
    input_tokens: Vec<Vec<u32>>,
    /// The request's pictures, decoded and cut into the tower's patch rows, in prompt order; the
    /// prompt's pads were expanded to their rows. `None` for a text request.
    pictures: Option<std::sync::Arc<crate::pictures::Pictures>>,
    parameters: GenerationParameters,
    hold: crate::quota::AdmissionHold,
    /// Whether the prompt this request rendered ends inside the declared reasoning span.
    ///
    /// `false` for every encoder request and for every generation request of a deployment that
    /// declared no span.
    pub(crate) reasoning_open: bool,
    /// The span this deployment declares, read beside the request's stop strings ([`ReasoningSpan::beside_stops`]).
    reasoning: ReasoningSpan,
    /// How many of the prompt's first tokens a following turn's prompt begins with ([`stable_prefix_of`]);
    /// `None` where it was not measured (nothing reads it, images, an encoder request) or the framing writes no
    /// generation prompt.
    stable_prefix_tokens: Option<usize>,
    /// The beginning of the answer that this request's prompt ends in ([`open_answer`]); empty for most.
    answer_opening: PromptText,
    /// How many tokens of a demanded call that is.
    call_opening_tokens: usize,
    /// The functions this request declared, for finding calls in its answer; empty when it
    /// declared none.
    tool_schemas: crate::tool_calls::ToolSchemas,
    /// The wall clock of the encode, taken in `prepare` at the instant it happened.
    ///
    /// Carried rather than re-timed: the call is steps 4 and 5, it has returned by the time the two
    /// flows diverge, and an `Instant` taken around a returned call would time the frame instead of
    /// the work. Measured in both arms of the service match, because 38.2 spells a character
    /// through the same tokenizer 38.1 does.
    tokenize_wall: Duration,
    /// Whether the body named no `max_tokens` (see [`FlowPlan::open_ended`]).
    open_ended: bool,
}

impl PreparedRequest {
    /// The prompt's stable prefix as the preparation read it.
    #[cfg(test)]
    pub(crate) const fn stable_prefix_tokens(&self) -> Option<usize> {
        self.stable_prefix_tokens
    }

    /// The security context steps 1 to 6 authenticated this request under.
    ///
    /// Read by [`crate::concurrent::ConcurrentServing::seat`] before anything is reserved, because
    /// the isolation gate has to see the context of the request that wants the seat and the request
    /// has not been admitted yet.
    /// The prompt this request will prefill, and the tokens a seat's residency is matched against.
    ///
    /// `ADR-0009`: the seat pool has to see the prompt **before** it picks a seat, because which
    /// seat already holds a prefix of it is the whole of what makes one seat better than another.
    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The prefill chunk this request's configuration pinned, which is the grid a reusable prefix
    /// is rounded down to.
    pub(crate) fn prefill_chunk_tokens(&self) -> ServingResult<usize> {
        Ok(usize::try_from(
            self.configuration
                .hardware(ConfigKey::PrefillChunkTokens)?
                .value(),
        )
        .unwrap_or(usize::MAX))
    }

    pub(crate) const fn context(&self) -> &SecurityContext {
        &self.context
    }
}

/// The slot every request of the one-at-a-time entry runs on.
///
/// Named rather than written as `0` at the call site, because the literal is the whole of what
/// "this path serves one request" meant before there was a second path: [`ServingEntry::serve`]
/// hands every request the same sequence, which is correct exactly while no two of them are in
/// flight together. [`crate::concurrent::ConcurrentServing`] is where a slot is *granted* instead.
const SOLE_SLOT: RequestSlotId = RequestSlotId::new(0);

/// The port a tensor-graph request needs (ADR-0047 §3).
const GRAPH_PORT: &str = "tensor graph";

/// A tensor-graph request has no text preparation: it is served by the entry's graph branch.
const NOT_TEXT: ServingRefusal = ServingRefusal::NotAnEncoderRequest {
    subject: "a tensor-graph request, which has no text preparation",
};

/// **D7: a tensor-graph request carries no text-only field.** Each present one is refused by name,
/// rather than accepted and ignored.
/// The task name `/v1/vision/detect` answers and refuses under.
pub const VISION_DETECT_TASK: &str = "vision.detect";

/// What steps 1 to 3 of a tensor-graph request established (S4d2): the authenticated context, the
/// catalog's pins, the configuration snapshot and the trace so far.
#[derive(Debug)]
struct GraphOpened {
    context: SecurityContext,
    pinned: crate::ports::GraphPinnedVersions,
    configuration: Vec<ConfigValueSnapshot>,
    trace: ServingTrace,
    opened_at: Instant,
}

/// A raw tensor request admitted and waiting for its run (G2).
/// **A raw tensor-graph request on its way** ([`ServingEntry::submit_tensor`]): what staging it established (or its refusal) and
/// its call, in flight or answered at its submit. Owed [`ServingEntry::finish_tensor`] on the same graph.
/// No drop guard: a held request dropped unfinished keeps its governor hold, and its call stays the graph's until the
/// graph's next submit collects it as stranded; every caller finishes what it holds (the voice loop on every path).
#[must_use = "a submitted request is owed its finish"]
pub struct HeldTensor {
    staged: ServingResult<StagedTensors>,
    pending: Option<crate::ports::PendingGraphRun>,
}

struct StagedTensors {
    context: SecurityContext,
    pinned: crate::ports::GraphPinnedVersions,
    configuration: Vec<ConfigValueSnapshot>,
    trace: ServingTrace,
    opened_at: Instant,
    hold: AdmissionHold,
    identifier: RequestId,
}

/// **An admitted detection request: phase 1's token** (S4d2, PM decisions R6 and B1). It owns the
/// request (its body and the body's reservation), what phase 1 established and the request's
/// [`AdmissionHold`]. It is `Send` when `R` is, so a receiving thread can decode with it
/// ([`Self::prepare`]); phase 2 ([`ServingEntry::run_detection`]) consumes it by value on the
/// thread that owns the graph. **Dropped anywhere else, it settles zero tokens and releases the
/// concurrency slot** through the hold's own drop; the request stays counted.
#[derive(Debug)]
pub struct AdmittedDetection<R> {
    request: R,
    header: ImageHeader,
    profile: &'static tenta_tensor_processors::Profile,
    /// What the input stage writes for the served graph: the normalised tensor, or the canvas's bytes.
    element: tenta_tensor_processors::InputElement,
    thresholds: tenta_tensor_processors::Thresholds,
    opened: GraphOpened,
    identifier: RequestId,
    hold: AdmissionHold,
}

/// **Phase 1 or the decode stopped before the run** (S4d2, B1): the refusal and the admitted
/// request's hold, for [`ServingEntry::settle_detection_stop`] to refund or settle. Dropped
/// unsettled, the hold settles zero tokens and releases its concurrency slot.
#[derive(Debug)]
pub struct DetectionStop {
    /// Why the request stopped.
    pub refusal: ServingRefusal,
    hold: AdmissionHold,
}

/// **A detection request decoded and prepared, waiting for phase 2** (S4d2): the token, the input
/// tensor and its growth of the body's reservation, the fit's geometry and the stage times.
#[derive(Debug)]
pub struct PreparedDetection<R> {
    admitted: AdmittedDetection<R>,
    input: PreparedInput,
    input_charge: TransientCharge,
    geometry: tenta_tensor_processors::Geometry,
    width: u32,
    height: u32,
    decode_wall: Duration,
    preprocess_wall: Duration,
}

/// **The profile's input tensor, as phase 2 frames it**: NCHW, little-endian binary32 or the canvas's
/// bytes (`element`), and its dimensions, borrowed into a one-tensor frame under the request's model
/// name.
#[derive(Debug)]
struct PreparedInput {
    tensor: Vec<u8>,
    element: tenta_tensor_processors::InputElement,
    dims: [u64; 4],
}

/// The one-tensor input frame of a prepared detection, under the request's model name.
fn detection_frame<R: std::borrow::Borrow<ServingRequest>>(
    prepared: &PreparedDetection<R>,
) -> ServingResult<TensorFrame<'_>> {
    let mut shape = [0_u64; 8];
    for (slot, extent) in shape.iter_mut().zip(prepared.input.dims) {
        *slot = extent;
    }
    let tensor = FrameTensor {
        port: 0,
        dtype: match prepared.input.element {
            tenta_tensor_processors::InputElement::F32 => {
                tenta_device::plugin::graph::GRAPH_DTYPE_F32
            }
            tenta_tensor_processors::InputElement::Byte => {
                tenta_device::plugin::graph::GRAPH_DTYPE_BYTE
            }
        },
        rank: 4,
        shape,
        bytes: &prepared.input.tensor,
    };
    TensorFrame::from_parts(prepared.admitted.request.borrow().model(), &[tensor]).map_err(|_| {
        ServingRefusal::Processor {
            rule: "the input frame",
        }
    })
}

/// Where a request stands between its checks and its answer (G2).
enum RunSlot {
    /// Checked, not yet run.
    Ready,
    /// Refused before or by the call.
    Stopped(ServingRefusal),
    /// Run: the outputs and how many requests the call carried.
    Ran(crate::ports::GraphRun, usize),
}

impl RunSlot {
    fn of(outcome: ServingResult<(crate::ports::GraphRun, usize)>) -> Self {
        match outcome {
            Ok((run, width)) => Self::Ran(run, width),
            Err(refusal) => Self::Stopped(refusal),
        }
    }
}

/// **Detection requests on their way** ([`ServingEntry::submit_detections`]): the batch, each request's slot so far, and the
/// call still in flight with the batch indices it carries. Owed [`ServingEntry::finish_detections`] on the same graph.
pub(crate) struct HeldDetections<R> {
    batch: Vec<PreparedDetection<R>>,
    slots: Vec<RunSlot>,
    held: Option<(Vec<usize>, crate::ports::PendingGraphRun)>,
}

impl<R> HeldDetections<R> {
    /// Whether a call is still in flight on the device (ABI 67): a graph that keeps none answered at its submit.
    pub(crate) fn in_flight(&self) -> bool {
        self.held
            .as_ref()
            .is_some_and(|(_, pending)| pending.in_flight())
    }

    /// Whether the call is no longer running on the device: answered at its submit, or finished there.
    pub(crate) fn finished(&self, graph: &mut dyn GraphModel) -> bool {
        self.held
            .as_ref()
            .is_none_or(|(_, pending)| graph.finished(pending))
    }
}

/// **One detection call put on its way**: its seats leased and its frames submitted ([`GraphModel::submit_many`]).
fn submit_frames<R: std::borrow::Borrow<ServingRequest>>(
    graph: &mut dyn GraphModel,
    members: &[&PreparedDetection<R>],
) -> crate::ports::PendingGraphRun {
    let submitted = (|| {
        let seat = graph.lease_call(members.len())?;
        let frames = members
            .iter()
            .map(|member| detection_frame(member))
            .collect::<ServingResult<Vec<_>>>()?;
        let bodies: Vec<Option<&TransientCharge>> = members
            .iter()
            .map(|member| Some(&member.input_charge))
            .collect();
        Ok(graph.submit_many(seat, &frames, &bodies))
    })();
    submitted.unwrap_or_else(|refusal| crate::ports::PendingGraphRun::answered(Err(refusal)))
}

/// **A submitted detection call's answers, each into its request's slot** ([`GraphModel::settle`]), as [`run_frames`] answers a
/// call it ran: a call refused for contention is run again one request at a time, so a batch refuses nothing a single
/// request would not.
fn settle_into<R: std::borrow::Borrow<ServingRequest>>(
    graph: &mut dyn GraphModel,
    batch: &[PreparedDetection<R>],
    slots: &mut [RunSlot],
    members: &[usize],
    pending: crate::ports::PendingGraphRun,
) {
    let outcomes: Vec<ServingResult<(crate::ports::GraphRun, usize)>> = match graph.settle(pending)
    {
        Ok(runs) if runs.len() == members.len() => {
            let width = runs.len();
            runs.into_iter().map(|run| Ok((run, width))).collect()
        }
        Ok(_) => members
            .iter()
            .map(|_| {
                Err(ServingRefusal::GraphRunFault {
                    subject: "answered count",
                })
            })
            .collect(),
        Err(ref refusal) if is_contention(refusal) && members.len() > 1 => {
            let prepared: Vec<&PreparedDetection<R>> = members
                .iter()
                .filter_map(|index| batch.get(*index))
                .collect();
            prepared
                .iter()
                .flat_map(|member| {
                    run_frames(
                        graph,
                        std::slice::from_ref(member),
                        &|prepared| detection_frame(prepared),
                        &|prepared| Some(&prepared.input_charge),
                    )
                })
                .collect()
        }
        Err(refusal) => members.iter().map(|_| Err(refusal.clone())).collect(),
    };
    for (index, outcome) in members.iter().zip(outcomes) {
        if let Some(slot) = slots.get_mut(*index) {
            *slot = RunSlot::of(outcome);
        }
    }
}

/// Whether a refusal is ordinary contention: the request is refunded, not counted.
const fn is_contention(refusal: &ServingRefusal) -> bool {
    matches!(
        refusal,
        ServingRefusal::GraphBusy(_)
            | ServingRefusal::GraphMemoryBusy(_)
            | ServingRefusal::GraphSeatsBusy { .. }
    )
}

/// The `members` of one graph run as one call on one leased seat, each funded by its own body
/// (`frame_of` and `body_of` name a member's frame and body). A call that is retryable contention
/// (a busy seat or run, a growth the account refused) and carries more than one request is run
/// again one request at a time, so a group refuses nothing a single request would not; any other
/// refusal is every request's.
fn run_frames<'a, T>(
    graph: &mut dyn GraphModel,
    members: &[&'a T],
    frame_of: &dyn Fn(&'a T) -> ServingResult<TensorFrame<'a>>,
    body_of: &dyn Fn(&'a T) -> Option<&'a TransientCharge>,
) -> Vec<ServingResult<(crate::ports::GraphRun, usize)>> {
    let together = (|| {
        let seat = graph.lease_seat()?;
        let frames = members
            .iter()
            .map(|member| frame_of(member))
            .collect::<ServingResult<Vec<_>>>()?;
        let bodies: Vec<Option<&TransientCharge>> =
            members.iter().map(|member| body_of(member)).collect();
        graph.run_many(&seat, &frames, &bodies)
    })();
    match together {
        Ok(runs) if runs.len() == members.len() => {
            let width = runs.len();
            runs.into_iter().map(|run| Ok((run, width))).collect()
        }
        Ok(_) => members
            .iter()
            .map(|_| {
                Err(ServingRefusal::GraphRunFault {
                    subject: "answered count",
                })
            })
            .collect(),
        Err(ref refusal) if is_contention(refusal) && members.len() > 1 => members
            .iter()
            .flat_map(|member| run_frames(graph, std::slice::from_ref(member), frame_of, body_of))
            .collect(),
        Err(refusal) => members.iter().map(|_| Err(refusal.clone())).collect(),
    }
}

/// A growth of a request's reservation the account refused: a closed account is the host's fault;
/// a demand past the room cannot occur for a served graph (its load kept its worst task request
/// free of held bytes) and is the host's fault too; anything else is contention, retryable and
/// refunded like the run's own.
fn growth_refusal(refusal: crate::graph_charges::HostTierRefusal) -> ServingRefusal {
    match refusal.fault {
        Some(fault) => ServingRefusal::GraphAccountFaulted(fault),
        None if refusal.exceeds_room() => ServingRefusal::GraphRunFault {
            subject: "a task request exceeds the graph account",
        },
        None => ServingRefusal::GraphMemoryBusy(refusal),
    }
}

impl<R: std::borrow::Borrow<ServingRequest>> AdmittedDetection<R> {
    /// The admitted request.
    pub fn request(&self) -> &ServingRequest {
        self.request.borrow()
    }

    /// **The decode and the profile's input half, off the thread that owns the graph** (S4d2,
    /// R6): the file decoded into upright `rgb8`, the profile's input half, and the input tensor
    /// framed under the served model's name. Every stage's demand grows the body's reservation
    /// before its buffers are allocated, and each growth is given back where its buffers are
    /// dropped (any thread: the account is shared). A decoder panic is caught here and answered
    /// as the host's fault, the request spent; a decoder's own allocator refusal still aborts the
    /// process, on whichever thread decodes (amendment §9).
    ///
    /// # Errors
    /// The stop, with the hold, for [`ServingEntry::settle_detection_stop`].
    pub fn prepare(self) -> Result<PreparedDetection<R>, Box<DetectionStop>> {
        match self.decode_and_frame() {
            Ok((input, input_charge, geometry, width, height, walls)) => Ok(PreparedDetection {
                admitted: self,
                input,
                input_charge,
                geometry,
                width,
                height,
                decode_wall: walls.0,
                preprocess_wall: walls.1,
            }),
            Err(refusal) => Err(Box::new(DetectionStop {
                refusal,
                hold: self.hold,
            })),
        }
    }

    #[allow(clippy::type_complexity)]
    fn decode_and_frame(
        &self,
    ) -> ServingResult<(
        PreparedInput,
        TransientCharge,
        tenta_tensor_processors::Geometry,
        u32,
        u32,
        (Duration, Duration),
    )> {
        let processor =
            |refusal: tenta_tensor_processors::TensorProcessorRefusal| ServingRefusal::Processor {
                rule: refusal.rule(),
            };
        let request = self.request.borrow();
        let (file, _) = request.detection().ok_or(ServingRefusal::TensorFrame)?;
        let base = request
            .frame_funding()
            .ok_or(ServingRefusal::GraphRunFault {
                subject: "a detection request without its body's reservation",
            })?;
        let profile = self.profile;
        let decoding = Instant::now();
        // **The decode is the profile's own** (TF-P02-080 slice D): a JPEG is decoded fused into
        // the rows the profile's resize reads (no `rgb8` image, no orientation copy), a PNG whole.
        let decode_charge = base
            .grow(self.header.input_demand(profile))
            .map_err(growth_refusal)?;
        let refused = |refusal: InputRefusal| match refusal {
            InputRefusal::Image(refusal) => ServingRefusal::Image(refusal),
            InputRefusal::Processor(refusal) => processor(refusal),
        };
        // The decoders run over untrusted bytes: a panic among them is caught here and answered
        // as the host's fault, with the request spent. Its buffers are dropped by the unwind and
        // the decode's growth with them.
        let input = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ImageInput::decode(file, &self.header, profile)
        }))
        .map_err(|_| ServingRefusal::Processor {
            rule: "the image decoder panicked",
        })?
        .map_err(refused)?;
        let decode_wall = decoding.elapsed();
        let preparing = Instant::now();
        let mut prepare_charge = base
            .grow(self.header.input_prepare_demand(profile))
            .map_err(growth_refusal)?;
        let (width, height) = input.upright();
        // The preparation finishes what the fused decode began on the same untrusted file: a
        // panic in it is the decoder's, as above.
        let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            input.prepare(profile, self.element)
        }))
        .map_err(|_| ServingRefusal::Processor {
            rule: "the image decoder panicked",
        })?
        .map_err(processor)?;
        drop(decode_charge);
        // **The prepared tensor is the run's input as it is** (TF-P02-080 CPU image path, slice
        // A): phase 2 frames it by borrowing (`TensorFrame::from_parts`), so no encoded copy of it
        // is made. The stage's scratch is dropped with `prepare`; its reservation is given back
        // down to the tensor it still funds.
        prepare_charge.shrink_to(prepared.tensor.len() as u64);
        let geometry = prepared.geometry;
        let input = PreparedInput {
            tensor: prepared.tensor,
            element: prepared.element,
            dims: prepared.dims,
        };
        let preprocess_wall = preparing.elapsed();
        Ok((
            input,
            prepare_charge,
            geometry,
            width,
            height,
            (decode_wall, preprocess_wall),
        ))
    }
}

impl<R: std::borrow::Borrow<ServingRequest>> PreparedDetection<R> {
    /// The admitted request.
    pub fn request(&self) -> &ServingRequest {
        self.admitted.request()
    }
}

fn refuse_text_only_fields(request: &ServingRequest) -> ServingResult<()> {
    const EXPECTED: &str = "absent for tensor-graph";
    let present = [
        ("messages", !request.turns().is_empty()),
        ("input", !request.inputs().is_empty()),
        ("overrides", !request.overrides().is_empty()),
        ("stop", !request.stop().is_empty()),
        ("seed", request.seed().is_some()),
        ("dimensions", request.dimensions().is_some()),
        (
            "response_format",
            *request.response_format() != tenta_request_runtime::intake::ResponseFormat::Text,
        ),
        (
            "window_policy",
            request.window_policy() != tenta_request_runtime::intake::PromptWindowPolicy::Full,
        ),
    ];
    match present.iter().find(|(_, present)| *present) {
        Some((field, _)) => Err(ServingRefusal::RequestFieldWrongType {
            field,
            expected: EXPECTED,
        }),
        None => Ok(()),
    }
}

/// Whether a decode turn produced a token or ended the run.
///
/// Two named answers rather than the token count, because the count is only ever read for its
/// zero: a step that committed nothing is the end of the run, and `if produced == 0` at three call
/// sites would be the same rule written three times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepProgress {
    /// The step committed at least one token; the run continues.
    Committed,
    /// The step committed nothing. It may still have released the bytes the detokenizer was
    /// holding, which is why the emission happens before this answer is read.
    Ended,
}

/// One admitted generation request between step 12 and step 24.
///
/// **This type is what "two requests at once" is made of.** The steps it holds are exactly the
/// steps [`ServingEntry::generate`] used to run inside one function call; holding them in a value
/// rather than on the stack is what lets two of them exist together, each with its own flow, its
/// own commit store, its own transform program, its own detokenizer and its own slot.
///
/// It is deliberately **not** `Clone` and holds the [`crate::quota::AdmissionHold`] by value: a
/// request in flight is a reservation taken, and a copy of one would be a second request spending
/// a budget that was granted once.
pub struct InFlightGeneration<R: FlowRuntime> {
    identifier: RequestId,
    slot: RequestSlotId,
    context: SecurityContext,
    hold: crate::quota::AdmissionHold,
    /// The seed this request draws by ([`ServingAnswer::seed`]).
    seed: Option<u64>,
    configuration_snapshot: Vec<ConfigValueSnapshot>,
    trace: ServingTrace,
    flow: RequestFlow<R::Store, R::Backend>,
    overhead: HostOverheadLedger,
    /// The prompt's tokenization, carried from `prepare`. See [`ServingAnswer::tokenize_wall`].
    ///
    /// The whole of it is spent before admission, so a request in flight carries a closed span and
    /// nothing here reads a clock for it.
    tokenize_wall: Duration,
    /// **The request's pictures until the tower has read the last**, in prompt order, and how many it has: the first part
    /// of the prompt, so no chunk of it is named or written while one is left ([`Self::picture`]).
    pictures: Option<std::sync::Arc<crate::pictures::Pictures>>,
    pictures_read: usize,
    /// When the first prompt chunk was handed to the flow, or `None` before any was. The tower's time is before it: the
    /// prompt's rate leaves it out, the first token's time does not.
    prefill_started: Option<Instant>,
    /// Steps 11 and 12's span: from the first prompt chunk to the commit of the last, which is
    /// where `ADR-0003` puts the boundary between the two phases of a trial. A prompt prefilled in
    /// several slices counts the wall time between its slices too, because that is what its client
    /// waited.
    prefill_wall: Duration,
    /// The prompt tokens the chunks of [`Self::prefill_slice`] wrote. See
    /// [`ServingAnswer::prefilled_tokens`].
    prefilled_tokens: usize,
    /// When the decode loop opened, or `None` while it has not.
    ///
    /// An `Option<Instant>` rather than an `Instant` set at admission, because the span
    /// `ADR-0003` asks for is steps 15 to 23 and a request that waited for a scheduler grant did
    /// not spend that wait generating. It is closed by [`Self::close_generation`].
    generation_started: Option<Instant>,
    generation_wall: Duration,
    emission_spent: Duration,
    /// The pool's figures when it could not cover this request's growth, which is also why the
    /// request's budget was lowered ([`Self::cap_for_capacity`]).
    capacity_short: Option<crate::ports::CapacityShort>,
    /// The named reason, kept once the request has ended on it.
    capacity_stop: Option<String>,
    /// A capacity end the flow refused, raised at the close ([`Self::close_generation`]).
    capacity_refusal: Option<tenta_request_runtime::error::StepCommitRefusal>,
}

impl<R: FlowRuntime> InFlightGeneration<R> {
    /// Which request this is.
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.identifier
    }

    /// Lets a request go that ends without an answer: what it kept of its steps is freed beside the rounds.
    pub(crate) fn let_go(self) {
        crate::ended_requests::free_beside_the_rounds(self.flow.into_history());
    }

    /// The slot, and therefore the sequence, this request's steps run on.
    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    /// The security context this request was admitted under.
    #[must_use]
    pub const fn context(&self) -> &SecurityContext {
        &self.context
    }

    /// **What this request's next decode step would ask the device for.**
    ///
    /// Forwarded from the flow, which asks the backend, so the number comes from the one place that
    /// also uses it to answer the step. A driver batching several seats into one dispatch gathers
    /// these; see [`tenta_request_runtime::stub::FlowBackend::pending_decode`] for why a wrong one
    /// is safe.
    #[must_use]
    pub fn pending_decode(&self) -> Option<tenta_request_runtime::stub::PendingDecode> {
        self.flow.pending_decode()
    }

    /// Reads what this request's own text proposes; see `tenta_request_runtime::stub::FlowBackend::note_own_text`.
    pub fn note_own_text(&self) {
        self.flow.note_own_text();
    }

    /// The draft this request's next step would propose; see
    /// `tenta_request_runtime::stub::FlowBackend::pending_draft`.
    pub fn pending_draft(&self) -> Vec<u32> {
        self.flow.pending_draft()
    }

    /// **The pool could not cover this request's growth: let it run on what it holds, then stop.**
    ///
    /// The request keeps generating while its promise lasts and ends by the token budget, so its
    /// `finish_reason` is `length`, its text is whole and the named reason is on the answer. With no
    /// room for even one more token it ends now. Never a hang, never a half-written step.
    ///
    /// **A tail the stream still held is committed in a flush and sent through `transport`** like every other
    /// record (the review of 93be22159, its Medium: a streaming client never received it, while the body did).
    pub fn cap_for_capacity(
        &mut self,
        short: crate::ports::CapacityShort,
        transport: &mut dyn OutputTransport,
    ) {
        let reason = short.to_string();
        if short.tokens_left == 0 {
            let ended = self.flow.end_for_capacity();
            // whatever was committed streams, a flush stored before a refusal too (the review of 613e2392a: the
            // refused branch streamed nothing while the body read the stored record)
            // (a record the transport could not take stays committed; the body reads it from the store)
            let _sent = self.flow.stream_outbox(transport);
            self.capacity_stop = Some(reason);
            if let Err(refusal) = ended {
                // a refused capacity end still ends the request: held to what it has generated, it takes no further
                // step (the review of 00a63877a, its Low 1), and the refusal is kept and raised at its close (the
                // review of 613e2392a, its Low 1: it was dropped, and the close answered HeldTextWithoutCommit)
                self.flow.cap_budget(Some(self.flow.generated().len()));
                self.capacity_refusal = Some(refusal);
            }
            return;
        }
        self.flow
            .cap_budget(Some(self.flow.generated().len() + short.tokens_left));
        self.capacity_short = Some(short);
        self.capacity_stop = Some(reason);
    }

    /// The pool has room again for this request: lift the cap it was held to.
    pub fn lift_capacity_cap(&mut self) {
        if self.capacity_short.take().is_some() {
            self.flow.cap_budget(None);
            self.capacity_stop = None;
        }
    }

    /// Whether the flow still has steps to take.
    #[must_use]
    pub fn is_generating(&self) -> bool {
        self.flow.is_generating()
    }

    /// How many prompt tokens are still to be prefilled; zero once the prompt is written and the
    /// request may take its first decode step.
    #[must_use]
    pub fn prefill_remaining(&self) -> usize {
        self.flow.prefill_remaining()
    }

    /// **The picture the tower reads next for this request**, `None` once it has read them all.
    #[must_use]
    pub fn picture(&self) -> Option<&crate::image_input::PreparedImage> {
        self.pictures.as_ref()?.images.get(self.pictures_read)
    }

    /// The tower holds the rows of [`Self::picture`]: the next one is due, or the prompt's first chunk.
    pub fn picture_written(&mut self) {
        self.pictures_read += 1;
        if self.picture().is_none() {
            self.pictures = None;
        }
    }

    /// **Whether this request's prefill has written a prompt chunk**: a prompt started, so no burst it is part of is led
    /// ([`tenta_schedule::planner::burst_lead`]).
    #[must_use]
    pub const fn prompt_started(&self) -> bool {
        self.prefilled_tokens > 0
    }

    /// How many of the prompt's pinned chunks are still to run; zero once it is written.
    #[must_use]
    pub fn prefill_chunks_remaining(&self) -> usize {
        self.flow.prefill_chunks_remaining()
    }

    /// The pinned chunk size this request's prompt is cut at.
    #[must_use]
    pub fn prefill_chunk_tokens(&self) -> usize {
        self.flow.prefill_chunk_tokens()
    }

    /// **What this request's next prefill chunk would ask the device for** (TF-P02-100): its own
    /// next pinned chunk, as the backend spells it, or `None` once the prompt is written and while a
    /// picture of it is not. A driver
    /// gathers these from several seats and offers them in one batched call before any of them
    /// takes its chunk ([`crate::ports::FlowRuntime::prepare_batched_prefill`]).
    #[must_use]
    pub fn pending_prefill(&self) -> Option<tenta_request_runtime::stub::PendingPrefill> {
        self.picture()
            .map_or_else(|| self.flow.pending_prefill(), |_| None)
    }

    /// **The next prompt chunk ends after `rows` of its rows** (a mixed round's piece,
    /// `tenta_request_runtime::flow::RequestFlow::cut_next_chunk`), `None` at its pinned end.
    pub const fn cut_next_chunk(&mut self, rows: Option<usize>) {
        self.flow.cut_next_chunk(rows);
    }

    /// **Whether another request waits for a snapshot inside this one's next `chunks` prefill chunks**, before the last one's end
    /// ([`tenta_request_runtime::flow::RequestFlow::is_awaited_within`]).
    #[must_use]
    pub fn is_awaited_within(&self, chunks: usize) -> bool {
        self.flow.is_awaited_within(chunks)
    }

    /// **What this request's next `most` prefill chunks would ask the device for** (ABI 72, group 48): its own next
    /// pinned chunks in order, as the backend spells them, for one prompt chunk run
    /// ([`crate::ports::FlowRuntime::prepare_chunk_run`]); each is then taken by [`Self::prefill_slice`] as before. The run
    /// ends where a handle is published, and with `past` goes on behind it.
    #[must_use]
    pub fn pending_prefill_run(
        &self,
        most: usize,
        past: bool,
    ) -> Vec<tenta_request_runtime::stub::PendingPrefill> {
        if self.picture().is_some() {
            return Vec::new();
        }
        self.flow.pending_prefill_run(most, past)
    }

    /// **Steps 11 and 12 for at most `most` chunks**, resuming where the last slice stopped.
    ///
    /// The chunks are the plan's, cut at the same boundaries and run in the same order whatever
    /// the slices are; a driver chooses only where to pause. Answers the prompt tokens still to
    /// be prefilled after this slice.
    pub fn prefill_slice(&mut self, most: usize) -> ServingResult<usize> {
        if self.picture().is_some() {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "a prompt chunk",
                reason: "a picture of the prompt is not read by the tower yet".to_owned(),
            });
        }
        let started = *self.prefill_started.get_or_insert_with(Instant::now);
        let before = self.flow.prefill_remaining();
        self.flow.prefill_chunks(most)?;
        self.prefill_wall = started.elapsed();
        let remaining = self.flow.prefill_remaining();
        self.prefilled_tokens = self
            .prefilled_tokens
            .saturating_add(before.saturating_sub(remaining));
        Ok(remaining)
    }

    /// **Opens the prefill span before this seat's next chunk reaches the device by another road
    /// than [`Self::prefill_slice`]**: a batched prefill call (ADR-0058) or a mixed round
    /// (TF-P02-128) runs the chunk on the device first, and the seat's own `prefill_slice` then only
    /// takes the held result. A span opened at that take missed the chunk's whole device time, so a
    /// prompt of one chunk left (a pass that attached a prefix) reported a prefill of microseconds
    /// and a cold prompt of two chunks only its second (found 2026-11-12, `tenta bench`). Called
    /// for every seat of a call the device ran, with the instant the call began; a span already
    /// open stays where it opened.
    pub fn open_prefill_span(&mut self, call_began: Instant) {
        self.prefill_started.get_or_insert(call_began);
    }

    /// How many tokens this request has committed so far.
    #[must_use]
    pub fn committed_tokens(&self) -> usize {
        self.flow.generated().len()
    }

    /// The most tokens this request may generate.
    #[must_use]
    pub fn token_budget(&self) -> usize {
        self.flow.token_budget()
    }

    /// Opens the span of steps 15 to 23.
    ///
    /// Timed for the same reason the prefill is: this span and the tokens the flow committed in it
    /// are the gate's primary metric, and a rate assembled outside the entry from a clock the entry
    /// did not read is a number that never entered the measured path.
    pub fn begin_generation(&mut self) {
        if self.generation_started.is_none() {
            self.generation_started = Some(Instant::now());
        }
    }

    /// One turn of steps 15 to 23, with step 21 **inside** it.
    ///
    /// The chapter puts the emission between the commit at step 20 and the repeat at step 23, so
    /// this drives `decode_once` and then `stream_outbox`, one iteration at a time. A turn taken
    /// before [`Self::begin_generation`] is a refusal rather than an unmeasured step.
    pub fn decode_step(
        &mut self,
        transport: &mut dyn OutputTransport,
    ) -> ServingResult<StepProgress> {
        if self.generation_started.is_none() {
            return Err(ServingRefusal::GenerationNotOpen {
                request: self.identifier,
            });
        }
        // Step 20: the commit. `decode_once` closes the iteration with step 23's marker, so the
        // trace stays the chapter's complete trace.
        let commit = crate::hot_trace::Span::start();
        let produced = self.flow.decode_once()?;
        commit.stop(crate::hot_trace::Point::DriverStepCommit);
        // Step 21: the emission of what *this* iteration committed, before the next one begins. It
        // reads the committed outbox and can therefore only carry text a commit has already made
        // durable — the order is structural, not a convention this loop keeps.
        let emission_started = Instant::now();
        let emit = crate::hot_trace::Span::start();
        self.flow.stream_outbox(transport)?;
        emit.stop(crate::hot_trace::Point::DriverStepEmit);
        self.emission_spent = self
            .emission_spent
            .saturating_add(emission_started.elapsed());
        // A step that committed no token ended the run. It may still have committed the suffix the
        // detokenizer was holding, which is why the dispatch above comes first.
        if produced == 0 {
            Ok(StepProgress::Ended)
        } else {
            Ok(StepProgress::Committed)
        }
    }

    /// Closes the decode loop and the span it was measured over; a capacity end the flow refused is raised here.
    pub fn close_generation(&mut self) -> ServingResult<()> {
        if let Some(refusal) = self.capacity_refusal.take() {
            return Err(refusal.into());
        }
        self.flow.close_generation()?;
        if let Some(started) = self.generation_started.take() {
            self.generation_wall = started.elapsed();
        }
        Ok(())
    }
}

/// The durability class the state hierarchy resolved, as `ARCH-STEP-COMMIT`'s ordering names it.
///
/// A number outside the three is a refusal rather than the nearest class: "the configuration asked
/// for a class this build does not have" and "ephemeral" are different answers.
fn durability_of(configuration: &ServingConfiguration) -> ServingResult<StepDurabilityClass> {
    let resolved = configuration.state(ConfigKey::StepDurabilityOrdinal)?;
    match resolved.value() {
        0 => Ok(StepDurabilityClass::Ephemeral),
        1 => Ok(StepDurabilityClass::DurableLocal),
        2 => Ok(StepDurabilityClass::DurableReplicated),
        other => Err(ServingRefusal::OverrideExceedsSecurityLimit {
            key: ConfigKey::StepDurabilityOrdinal.as_str(),
            level: "state hierarchy",
            requested: other,
            limit: 2,
        }),
    }
}

/// Thousandths as a unit fraction. The configuration carries integers so every key has one type;
/// `GenerationParameters` carries the fraction, and this is the one place the two meet.
fn milli_to_unit(milli: u64) -> f32 {
    // The cast cannot lose meaning: the hard limits bound both keys at 1000.
    (milli as f32) / 1000.0
}
