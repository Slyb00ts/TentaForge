// =============================================================================
// File: request.rs
// Description: The one request type the entry takes, whatever the transport was, and the trace of
//              chapter 38.1 steps it went through.
// Example: let request = ServingRequest::generation(credential, "bielik-11b", turns);
// =============================================================================

//! `ADR-0004` point 1 makes the measured path "one public entry of `tenta-serving` called by the
//! same code whether the request arrived over HTTP or through `runtime/tools/tenta`". That sentence
//! is only true if there is one request type. Two — one parsed from a socket and one built by a
//! CLI — would be two paths that happen to run the same function, and the first divergence between
//! them would be invisible.
//!
//! So [`ServingRequest`] is what the entry takes, and the HTTP reader's whole job is to produce one.
//! The CLI builds the same value directly. `http_and_cli_share_one_path` compares the traces of
//! both and the answers of both.
//!
//! ## The trace
//!
//! [`ServingTrace`] holds `tenta_request_runtime::FlowStep` values and defines no step vocabulary of
//! its own — chapter 38.1's list already lives in exactly one place, and a second twenty-six-name
//! enum here would be that list held in agreement by hand. What this crate adds is the two steps
//! the flow's own recorder refuses to record: the chat template and the tokenizer are marked
//! `FlowScope::CallerSupplied` there precisely because that crate does not perform them, and this
//! crate is the caller that does.

use crate::auth::PresentedCredential;
use crate::config::ConfigKey;
use crate::error::{ServingRefusal, ServingResult};
use crate::graph_charges::TransientCharge;
use crate::ports::PromptTurn;
use crate::tensor_frame::TensorFrame;
use crate::tool_calls::ForcedCall;
use std::fmt;
use tenta_request_runtime::intake::{PromptWindowPolicy, ResponseFormat};
use tenta_request_runtime::step::FlowStep;

/// Which of chapter 38's flows a request is.
///
/// Closed, and a name this build does not know is a refusal. 38.3's iterative non-token flow is
/// deliberately absent: this card does not implement it, and a variant with no implementation
/// behind it would be a promise the entry cannot keep. [`Self::TensorGraph`] is ADR-0047's one
/// graph class: its request carries one canonical tensor frame, and the entry refuses it with
/// `PortNotInstalled` until a graph port is installed (TF-P02-080 S4c2c).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ServiceClass {
    /// Chapter 38.1: autoregressive generation, with a decode loop.
    Generation,
    /// Chapter 38.2: an encoder producing an embedding.
    Embedding,
    /// Chapter 38.2: an encoder producing a score for a query and a document.
    Reranking,
    /// ADR-0047: one pure tensor-graph run over a canonical `TFTRFRM1` frame.
    TensorGraph,
}

impl ServiceClass {
    pub const ALL: &'static [Self] = &[
        Self::Generation,
        Self::Embedding,
        Self::Reranking,
        Self::TensorGraph,
    ];
    pub const NAMES: &'static [&'static str] =
        &["generation", "embedding", "reranking", "tensor-graph"];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generation => "generation",
            Self::Embedding => "embedding",
            Self::Reranking => "reranking",
            Self::TensorGraph => "tensor-graph",
        }
    }

    /// Parses a name, refusing one this build does not know.
    ///
    /// A refusal rather than a default. "Unknown service class" and "generation" are different
    /// answers, and answering the second to the first is how a typo becomes a bill.
    pub fn parse(name: &str) -> ServingResult<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|class| class.as_str() == name)
            .ok_or_else(|| ServingRefusal::UnknownServiceClass {
                named: name.to_owned(),
            })
    }

    /// Whether this class runs the decode loop, and therefore holds a logical state.
    #[must_use]
    pub const fn is_autoregressive(self) -> bool {
        match self {
            Self::Generation => true,
            Self::Embedding | Self::Reranking | Self::TensorGraph => false,
        }
    }
}

impl fmt::Display for ServiceClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One request, whatever transport it arrived on.
///
/// `Clone` stays because the chat-completions intake and existing tests copy text requests. For a
/// graph request a clone copies the whole owned frame body (up to the 64 MiB + 4096 B transport
/// bound) and that copy is not funded by any account: no serving path clones a graph request, and
/// S4d's funding must not add one. `PartialEq` is gone: no caller compares requests.
#[derive(Clone, Debug)]
pub struct ServingRequest {
    credential: PresentedCredential,
    service: ServiceClass,
    model: String,
    turns: Vec<PromptTurn>,
    inputs: Vec<String>,
    overrides: Vec<(ConfigKey, u64)>,
    window_policy: PromptWindowPolicy,
    stop: Vec<String>,
    /// The seed the client named.
    seed: Option<u64>,
    /// The seed of its own that a request naming none draws by ([`Self::drawing_seed`]).
    own_seed: std::sync::OnceLock<u64>,
    /// The shape this request asked its answer to take, as the client declared it.
    ///
    /// Untrusted text and a form name, carried across unparsed. It is compiled into a running
    /// constraint at step 19's factory, where the admitted model's vocabulary is — a schema that
    /// nothing satisfies is refused there, before a token exists, rather than here.
    response_format: ResponseFormat,
    /// **How many leading dimensions of each pooled vector the answer keeps** (Matryoshka
    /// truncation, TF-P02-079), or `None` for the whole vector. The kept part is L2-normalized
    /// again. Meaningful for an embedding request only.
    dimensions: Option<u32>,
    /// **The one canonical ADR-0047 tensor frame a graph request owns**, moved in whole and
    /// admitted by [`TensorFrame::decode`] before the request exists. Empty, and never allocated,
    /// for every text request. The model name above is the frame's own name, so the two cannot
    /// disagree.
    frame: Vec<u8>,
    /// **The reservation that funds `frame`'s allocation**, when the frame was received into a
    /// funded body (S4d E4: reserved at `Content-Length` before any body byte was read). Given back
    /// when the last request holding it is dropped, which is where the body is freed. The run
    /// grows it rather than reserving beside it. `None` for every text request and for a frame
    /// a caller built itself. Shared by a clone, which copies the body unfunded (see above).
    frame_funding: Option<std::sync::Arc<TransientCharge>>,
    /// **A task route's image request** (S4d step 4): where the uploaded file lies in the funded
    /// body, and the request's threshold overrides. `None` for every other request; when set,
    /// `frame` holds the received `multipart/form-data` body, not a tensor frame.
    detection: Option<DetectionTask>,
    /// The functions this request declares (`{"type":"function","function":{…}}` each), rendered
    /// into the prompt by the model's chat template and the reason the answer is searched for
    /// calls. Empty for every request that declares none.
    tools: Vec<tenta_templates::TemplateData>,
    /// The call the answer has to make, where the request demands one.
    forced_call: Option<ForcedCall>,
    /// Extra values for the chat template (`reasoning_effort`, `enable_thinking`, …).
    template_variables: Vec<(String, tenta_templates::TemplateData)>,
    /// The prompt this request was rendered and tokenized into, once it was ([`KeptPrompt`]).
    kept_prompt: KeptPromptCell,
    /// The prompt its gatherer made off the loop ([`crate::gathered_prompt`]), for the loop's first preparation.
    gathered_prompt: GatheredPromptCell,
    /// Its pictures once they were read ([`crate::pictures`]), until a seat has them.
    pictures: PicturesCell,
    /// When it was read from its bytes.
    arrived: std::time::Instant,
}

/// **A generation request's prompt after the chat template and the tokenizer, kept with the request** (the review of
/// 6c96e1b6e: a request put back to its queue was authenticated, rendered and tokenized again at every ask, every 10 to
/// 500 ms for a seating waiting on the device's room, and a prompt may be hundreds of thousands of tokens). Only the
/// part that is a function of the request, of the two preprocessing versions and of the reasoning span it was made
/// under: the credential, the catalogue, the configuration, the live re-check and the quota are asked again at every
/// preparation. The tokens already carry each picture's pads; the decoded pictures are kept beside it under a bound of
/// their own ([`crate::pictures`]).
#[derive(Debug)]
pub(crate) struct KeptPrompt {
    /// The template and tokenizer that made it; a preparation under any other makes its own.
    pub(crate) preprocessing: crate::encode::PreprocessingVersions,
    /// The reasoning span the entry declared; `reasoning_open` was read under it.
    pub(crate) reasoning: crate::reasoning::ReasoningSpan,
    pub(crate) tokens: Vec<u32>,
    pub(crate) reasoning_open: bool,
    /// The prompt's stable prefix as it was measured then (`None`: not measured, or no generation prompt).
    pub(crate) stable_prefix_tokens: Option<usize>,
    /// The wall clock of the encode, when it happened.
    pub(crate) tokenize_wall: std::time::Duration,
}

/// Where a request keeps its [`KeptPrompt`]. **A clone keeps none**: a copy may be given other tools or template
/// values, and it renders its own prompt.
#[derive(Default)]
struct KeptPromptCell(std::sync::OnceLock<std::sync::Arc<KeptPrompt>>);

impl Clone for KeptPromptCell {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for KeptPromptCell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(if self.0.get().is_some() {
            "KeptPrompt(kept)"
        } else {
            "KeptPrompt(none)"
        })
    }
}

/// Where a request carries the prompt its gatherer made. **A clone carries none**, as a clone keeps no
/// [`KeptPrompt`].
#[derive(Default)]
struct GatheredPromptCell(Option<std::sync::Arc<crate::gathered_prompt::GatheredPrompt>>);

impl Clone for GatheredPromptCell {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for GatheredPromptCell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(if self.0.is_some() {
            "GatheredPrompt(made)"
        } else {
            "GatheredPrompt(none)"
        })
    }
}

/// Where a request keeps its decoded pictures while it waits. **A clone keeps none**, as it keeps no [`KeptPrompt`].
#[derive(Debug, Default)]
struct PicturesCell(std::sync::Mutex<Option<ReadPictures>>);

/// A request's pictures as they were read, or why they cannot be.
type ReadPictures = ServingResult<std::sync::Arc<crate::pictures::Pictures>>;

impl Clone for PicturesCell {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// **What `/v1/vision/detect` asks of a profiled graph** (S4d step 4): the uploaded file's span in
/// the received body and the request's own thresholds, each a decimal in `[0, 1]` that the
/// profile admits once (processors.md §4.3, §5.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectionTask {
    /// The file's first byte in the body.
    pub start: usize,
    /// One past its last byte.
    pub end: usize,
    /// The score threshold override, if any.
    pub score_threshold: Option<f64>,
    /// The IoU threshold override, if any.
    pub iou_threshold: Option<f64>,
}

impl ServingRequest {
    /// A generation request: a conversation, and the model to answer it with.
    #[must_use]
    pub fn generation(
        credential: PresentedCredential,
        model: &str,
        turns: Vec<PromptTurn>,
    ) -> Self {
        Self {
            credential,
            service: ServiceClass::Generation,
            model: model.to_owned(),
            turns,
            inputs: Vec::new(),
            overrides: Vec::new(),
            window_policy: PromptWindowPolicy::Full,
            stop: Vec::new(),
            seed: None,
            own_seed: std::sync::OnceLock::new(),
            response_format: ResponseFormat::Text,
            dimensions: None,
            frame: Vec::new(),
            frame_funding: None,
            detection: None,
            tools: Vec::new(),
            forced_call: None,
            template_variables: Vec::new(),
            kept_prompt: KeptPromptCell::default(),
            gathered_prompt: GatheredPromptCell::default(),
            pictures: PicturesCell::default(),
            arrived: std::time::Instant::now(),
        }
    }

    /// An encoder request: inputs to embed or to score, and the model to do it with.
    #[must_use]
    pub fn encoder(
        credential: PresentedCredential,
        service: ServiceClass,
        model: &str,
        inputs: Vec<String>,
    ) -> Self {
        Self {
            credential,
            service,
            model: model.to_owned(),
            turns: Vec::new(),
            inputs,
            overrides: Vec::new(),
            window_policy: PromptWindowPolicy::Full,
            stop: Vec::new(),
            seed: None,
            own_seed: std::sync::OnceLock::new(),
            response_format: ResponseFormat::Text,
            dimensions: None,
            frame: Vec::new(),
            frame_funding: None,
            detection: None,
            tools: Vec::new(),
            forced_call: None,
            template_variables: Vec::new(),
            kept_prompt: KeptPromptCell::default(),
            gathered_prompt: GatheredPromptCell::default(),
            pictures: PicturesCell::default(),
            arrived: std::time::Instant::now(),
        }
    }

    /// **A tensor-graph request: one canonical `TFTRFRM1` body, moved in** (ADR-0047 §3).
    ///
    /// The whole body is admitted by the allocation-free borrowed reader before anything is
    /// owned; malformed or non-canonical content is the typed [`ServingRefusal::TensorFrame`] and
    /// allocates nothing. The model is the frame's own name, copied once after admission (at most
    /// 256 bytes). Structural validity grants no model, port or backend authority: the catalog,
    /// the owner, the version branch and the loaded ports are checked by the entry.
    pub fn tensor_graph(credential: PresentedCredential, frame: Vec<u8>) -> ServingResult<Self> {
        let model = TensorFrame::decode(&frame)
            .map_err(|_| ServingRefusal::TensorFrame)?
            .model()
            .to_owned();
        Ok(Self {
            credential,
            service: ServiceClass::TensorGraph,
            model,
            turns: Vec::new(),
            inputs: Vec::new(),
            overrides: Vec::new(),
            window_policy: PromptWindowPolicy::Full,
            stop: Vec::new(),
            seed: None,
            own_seed: std::sync::OnceLock::new(),
            response_format: ResponseFormat::Text,
            dimensions: None,
            frame,
            frame_funding: None,
            detection: None,
            tools: Vec::new(),
            forced_call: None,
            template_variables: Vec::new(),
            kept_prompt: KeptPromptCell::default(),
            gathered_prompt: GatheredPromptCell::default(),
            pictures: PicturesCell::default(),
            arrived: std::time::Instant::now(),
        })
    }

    /// **A tensor-graph request over a received, funded body** (S4d E4): as
    /// [`Self::tensor_graph`], with the reservation that funded the body's allocation moved in
    /// beside it, so the body and its funding are owned and given back together.
    ///
    /// # Errors
    /// [`ServingRefusal::TensorFrame`] for a malformed body; [`ServingRefusal::GraphRunFault`]
    /// when the reservation is smaller than the body's allocation (a transport defect, never the
    /// client's).
    pub fn received_tensor_graph(
        credential: PresentedCredential,
        frame: Vec<u8>,
        funding: TransientCharge,
    ) -> ServingResult<Self> {
        if funding.bytes() < frame.capacity() as u64 {
            return Err(ServingRefusal::GraphRunFault {
                subject: "a received body larger than its reservation",
            });
        }
        let mut request = Self::tensor_graph(credential, frame)?;
        request.frame_funding = Some(std::sync::Arc::new(funding));
        Ok(request)
    }

    /// **A detection request over a received, funded `multipart/form-data` body** (S4d step 4):
    /// the body and the reservation that funded its allocation move in together; `task` names the
    /// uploaded file's span in it. The entry decodes the file only after admission.
    ///
    /// # Errors
    /// [`ServingRefusal::GraphRunFault`] when the reservation is smaller than the body's
    /// allocation, or the span is not inside the body (a transport defect, never the client's).
    pub fn received_detection(
        credential: PresentedCredential,
        model: &str,
        body: Vec<u8>,
        funding: TransientCharge,
        task: DetectionTask,
    ) -> ServingResult<Self> {
        if funding.bytes() < body.capacity() as u64 {
            return Err(ServingRefusal::GraphRunFault {
                subject: "a received body larger than its reservation",
            });
        }
        if task.start > task.end || task.end > body.len() {
            return Err(ServingRefusal::GraphRunFault {
                subject: "an image span outside its body",
            });
        }
        Ok(Self {
            credential,
            service: ServiceClass::TensorGraph,
            model: model.to_owned(),
            turns: Vec::new(),
            inputs: Vec::new(),
            overrides: Vec::new(),
            window_policy: PromptWindowPolicy::Full,
            stop: Vec::new(),
            seed: None,
            own_seed: std::sync::OnceLock::new(),
            response_format: ResponseFormat::Text,
            dimensions: None,
            frame: body,
            frame_funding: Some(std::sync::Arc::new(funding)),
            detection: Some(task),
            tools: Vec::new(),
            forced_call: None,
            template_variables: Vec::new(),
            kept_prompt: KeptPromptCell::default(),
            gathered_prompt: GatheredPromptCell::default(),
            pictures: PicturesCell::default(),
            arrived: std::time::Instant::now(),
        })
    }

    /// The uploaded file and the task of a detection request; `None` for every other request.
    #[must_use]
    pub fn detection(&self) -> Option<(&[u8], DetectionTask)> {
        let task = self.detection?;
        Some((self.frame.get(task.start..task.end)?, task))
    }

    /// The reservation that funds this request's received frame body, if it has one.
    #[must_use]
    pub fn frame_funding(&self) -> Option<&TransientCharge> {
        self.frame_funding.as_deref()
    }

    /// The admitted canonical frame of a tensor-graph request, borrowed from the request.
    ///
    /// Decoded again on each call, which allocates nothing. A request that carries no frame — a
    /// text request, or a `TensorGraph` class built through [`Self::encoder`] — refuses with
    /// [`ServingRefusal::TensorFrame`] rather than offering an empty frame.
    pub fn tensor_frame(&self) -> ServingResult<TensorFrame<'_>> {
        TensorFrame::decode(&self.frame).map_err(|_| ServingRefusal::TensorFrame)
    }

    /// Keeps the first `dimensions` dimensions of every pooled vector, normalized again
    /// (Matryoshka truncation). The encoder flow refuses a count of zero or one past the vector.
    #[must_use]
    pub const fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// The Matryoshka truncation this request asked for, if any.
    #[must_use]
    pub const fn dimensions(&self) -> Option<u32> {
        self.dimensions
    }

    /// Adds a request-level configuration override. It is the strongest level of the model
    /// hierarchy and still cannot cross a capability or a hard limit.
    #[must_use]
    pub fn overriding(mut self, key: ConfigKey, value: u64) -> Self {
        self.overrides.push((key, value));
        self
    }

    #[must_use]
    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    #[must_use]
    pub const fn with_window_policy(mut self, policy: PromptWindowPolicy) -> Self {
        self.window_policy = policy;
        self
    }

    /// The shape this request requires of its answer.
    #[must_use]
    pub fn with_response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = format;
        self
    }

    #[must_use]
    pub const fn credential(&self) -> &PresentedCredential {
        &self.credential
    }

    #[must_use]
    pub const fn service(&self) -> ServiceClass {
        self.service
    }

    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    #[must_use]
    pub fn turns(&self) -> &[PromptTurn] {
        &self.turns
    }

    /// The same request declaring functions to the model.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<tenta_templates::TemplateData>) -> Self {
        self.tools = tools;
        self.kept_prompt = KeptPromptCell::default();
        self.gathered_prompt = GatheredPromptCell::default();
        self
    }

    /// The same request demanding a call of its answer.
    #[must_use]
    pub(crate) fn with_forced_call(mut self, forced: Option<ForcedCall>) -> Self {
        self.forced_call = forced;
        self.kept_prompt = KeptPromptCell::default();
        self.gathered_prompt = GatheredPromptCell::default();
        self
    }

    /// The same request setting values the chat template reads.
    #[must_use]
    pub fn with_template_variables(
        mut self,
        variables: Vec<(String, tenta_templates::TemplateData)>,
    ) -> Self {
        self.template_variables = variables;
        self.kept_prompt = KeptPromptCell::default();
        self.gathered_prompt = GatheredPromptCell::default();
        self
    }

    /// The prompt this request was already rendered and tokenized into under `preprocessing`, if it was.
    pub(crate) fn kept_prompt(
        &self,
        preprocessing: &crate::encode::PreprocessingVersions,
        reasoning: &crate::reasoning::ReasoningSpan,
    ) -> Option<&KeptPrompt> {
        self.kept_prompt
            .0
            .get()
            .map(std::sync::Arc::as_ref)
            .filter(|kept| kept.preprocessing == *preprocessing && kept.reasoning == *reasoning)
    }

    /// The bytes this request's kept prompt holds: four a token, nothing else.
    #[cfg(test)]
    pub(crate) fn kept_bytes(&self) -> usize {
        self.kept_prompt
            .0
            .get()
            .map_or(0, |kept| kept.tokens.len() * std::mem::size_of::<u32>())
    }

    /// Keeps the prompt this request was rendered and tokenized into; the first kept stands.
    pub(crate) fn keep_prompt(&self, kept: std::sync::Arc<KeptPrompt>) {
        let _first_stands = self.kept_prompt.0.set(kept);
    }

    /// When it was read from its bytes, which its pictures may delay the seating of.
    pub(crate) const fn arrived(&self) -> std::time::Instant {
        self.arrived
    }

    /// Its decoded pictures, once they were read and no seat has taken them, or the refusal their reading met.
    pub(crate) fn pictures(&self) -> Option<ReadPictures> {
        self.pictures_cell().clone()
    }

    /// Keeps the pictures, or their refusal, while the request waits.
    pub(crate) fn keep_pictures(&self, own: ReadPictures) {
        *self.pictures_cell() = Some(own);
    }

    /// A seat has the pictures: the request holds them no longer.
    pub(crate) fn pictures_seated(&self) {
        *self.pictures_cell() = None;
    }

    fn pictures_cell(&self) -> std::sync::MutexGuard<'_, Option<ReadPictures>> {
        self.pictures
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The same request carrying the prompt its gatherer made.
    pub(crate) fn with_gathered_prompt(
        mut self,
        gathered: crate::gathered_prompt::GatheredPrompt,
    ) -> Self {
        self.gathered_prompt = GatheredPromptCell(Some(std::sync::Arc::new(gathered)));
        self
    }

    /// The prompt its gatherer made, **only where `template` and `encoder` are the very ports that made it** (or ports
    /// the server declared to make the same prompt, a replica's) under `preprocessing` and `reasoning`; `None` where the
    /// loop makes its own.
    pub(crate) fn gathered_prompt(
        &self,
        template: &dyn crate::ports::ChatTemplateRenderer,
        encoder: &dyn crate::ports::PromptEncoder,
        preprocessing: &crate::encode::PreprocessingVersions,
        reasoning: &crate::reasoning::ReasoningSpan,
    ) -> Option<&crate::gathered_prompt::GatheredPrompt> {
        self.gathered_prompt
            .0
            .as_deref()
            .filter(|gathered| gathered.made_for(template, encoder, preprocessing, reasoning))
    }

    /// **The tokens its gatherer encoded this request's prompt into**, where `ports` are the ones that made them;
    /// `None` where the caller encodes the prompt itself. What the replica router reads instead of a second encode. A
    /// picture is its one placeholder here, as in the router's own encode.
    #[must_use]
    pub fn gathered_tokens(&self, ports: &crate::ports::InstalledPorts<'_>) -> Option<&[u32]> {
        let (template, encoder) = (ports.template?, ports.encoder?);
        let gathered = self.gathered_prompt.0.as_deref()?;
        let preprocessing = crate::encode::PreprocessingVersions {
            template: template.template_version(),
            tokenizer: encoder.tokenizer_version(),
        };
        let made = gathered.made().as_ref().ok()?;
        gathered
            .made_by(template, encoder, &preprocessing)
            .then_some(made.tokens.as_slice())
    }

    /// Whether a turn of this request carries a picture.
    pub(crate) fn has_pictures(&self) -> bool {
        self.turns.iter().any(|turn| !turn.images.is_empty())
    }

    /// The functions this request declares.
    #[must_use]
    pub fn tools(&self) -> &[tenta_templates::TemplateData] {
        &self.tools
    }

    /// The call the answer has to make, where this request demands one.
    #[must_use]
    pub(crate) const fn forced_call(&self) -> Option<&ForcedCall> {
        self.forced_call.as_ref()
    }

    /// What this request asks of the chat template beyond its conversation.
    #[must_use]
    pub fn render_context(&self) -> crate::ports::RenderContext<'_> {
        crate::ports::RenderContext {
            tools: &self.tools,
            variables: &self.template_variables,
            response_format: Some(&self.response_format),
        }
    }

    #[must_use]
    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    #[must_use]
    pub fn overrides(&self) -> &[(ConfigKey, u64)] {
        &self.overrides
    }

    #[must_use]
    pub const fn window_policy(&self) -> PromptWindowPolicy {
        self.window_policy
    }

    #[must_use]
    pub fn stop(&self) -> &[String] {
        &self.stop
    }

    /// The seed the client named, `None` where it named none.
    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// **The seed this request's tokens are drawn by**: the one the client named, else one of its own from the system's
    /// generator.
    ///
    /// Its own is drawn once and kept with the request: a request put back to its queue is prepared again at every ask and
    /// reads the same one, and what is swapped, moved or written again behind it was opened with it. Until 2026-12-25 a
    /// request that named none drew by seed zero, so all of them drew the same numbers and asking again gave the same
    /// text.
    ///
    /// It has 53 bits, so that a client can write the number the server prints into a JSON body and have the text again.
    pub(crate) fn drawing_seed(&self) -> ServingResult<u64> {
        if let Some(seed) = self.seed.or_else(|| self.own_seed.get().copied()) {
            return Ok(seed);
        }
        let mut drawn = [0; 8];
        tenta_device::plugin::exchange_link::fill_random(&mut drawn).map_err(|_| {
            ServingRefusal::PolicySourceUnreachable {
                subject: "the system's random generator",
            }
        })?;
        Ok(*self
            .own_seed
            .get_or_init(|| u64::from_le_bytes(drawn) >> 11))
    }

    #[must_use]
    pub const fn response_format(&self) -> &ResponseFormat {
        &self.response_format
    }
}

/// The steps of chapter 38.1 one request went through, in the order it went through them.
///
/// The vocabulary is `tenta-request-runtime`'s [`FlowStep`]. This crate adds no names of its own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServingTrace {
    entered: Vec<FlowStep>,
}

impl ServingTrace {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a step this crate performed.
    ///
    /// Only the two the flow's own recorder refuses — the template and the tokenizer — plus the
    /// encoder flow's steps, which have no `RequestFlow` behind them at all. Everything else is
    /// merged from the flow's recorder rather than asserted here, so this crate cannot claim a step
    /// the flow did not take.
    pub fn entered(&mut self, step: FlowStep) {
        self.entered.push(step);
    }

    /// Merges the flow's own trace, keeping the order the flow entered its steps in.
    pub fn merge(&mut self, flow: &[FlowStep]) {
        self.entered.extend_from_slice(flow);
    }

    /// Every step entered, in order, including repeats from the two loops.
    #[must_use]
    pub fn steps(&self) -> &[FlowStep] {
        &self.entered
    }

    /// The distinct steps, in the chapter's order.
    #[must_use]
    pub fn distinct(&self) -> Vec<FlowStep> {
        FlowStep::SEQUENCE
            .iter()
            .copied()
            .filter(|step| self.entered.contains(step))
            .collect()
    }

    /// Whether one step was entered.
    #[must_use]
    pub fn holds(&self, step: FlowStep) -> bool {
        self.entered.contains(&step)
    }

    /// The steps of the chapter that were **not** entered.
    ///
    /// Present so a report can say what a run did not do without a reader having to subtract two
    /// lists by eye.
    #[must_use]
    pub fn absent(&self) -> Vec<FlowStep> {
        FlowStep::SEQUENCE
            .iter()
            .copied()
            .filter(|step| !self.entered.contains(step))
            .collect()
    }

    /// The one-line rendering both the evidence and the CLI print.
    #[must_use]
    pub fn render(&self) -> String {
        self.distinct()
            .iter()
            .map(|step| {
                format!(
                    "{}:{}",
                    step.position().unwrap_or_default(),
                    step.as_str().replace(' ', "-")
                )
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}
