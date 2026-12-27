// =============================================================================
// File: error.rs
// Description: Every way the serving entry refuses, with the thing it refused named in the value.
// Example: Err(ServingRefusal::BodyTooLarge { bytes: 9_000_000, limit: 1_048_576 })
// =============================================================================

//! One refusal type for the whole entry, `#[non_exhaustive]`, with no `Other` and no `Unknown`.
//!
//! Every variant carries what was compared, because a refusal that says "invalid request" is a
//! refusal a reader has to reproduce to understand. Where a refusal comes from another crate it is
//! wrapped rather than flattened: `tenta-security`'s and `tenta-request-runtime`'s refusals are
//! already precise and rewriting them here would be a second vocabulary for the same events.

use std::fmt;
use tenta_core_types::RequestId;
use tenta_device::plugin::{PluginRefusal, SourceGateRefusal};
use tenta_request_runtime::StepCommitRefusal;
use tenta_security::SecurityRefusal;
use tenta_structured_output::ConstraintRefusal;

/// **Why a speech request was refused**, by the name the client reads (`TF-P02-081`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechCode {
    /// The file is not audio this server decodes.
    AudioUnreadable,
    /// The decoded duration is past the limit.
    AudioTooLong,
    /// The upload is past the byte limit.
    AudioTooLarge,
    /// The `language` field names no language.
    LanguageUnknown,
    /// The named model is not a speech model.
    ModelNotSpeech,
    /// The `response_format` field names no format.
    ResponseFormatUnknown,
    /// A `prompt` field the model's tokenizer cannot encode as text: it spells a special token
    /// (`<|endoftext|>`, a language, a timestamp), which the reference tokenizer refuses too.
    PromptUnencodable,
    /// A `/v1/audio/speech` body that is not a JSON object with a usable `input` or `phonemes`.
    InputInvalid,
    /// Text was given and the voice has no phonemizer yet: only a phoneme string (`phonemes`) is served.
    PhonemizerUnavailable,
    /// The `input` of a voice that reads text is past the operator's bounds (characters, or chunks once cut).
    InputTooLong,
    /// The `voice` field names no style the voice model holds.
    VoiceUnknown,
}

impl SpeechCode {
    /// The code a client reads.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AudioUnreadable => "audio_unreadable",
            Self::AudioTooLong => "audio_too_long",
            Self::AudioTooLarge => "audio_too_large",
            Self::LanguageUnknown => "language_unknown",
            Self::ModelNotSpeech => "model_not_speech",
            Self::ResponseFormatUnknown => "response_format_unknown",
            Self::PromptUnencodable => "prompt_unencodable",
            Self::InputInvalid => "input_invalid",
            Self::PhonemizerUnavailable => "phonemizer_unavailable",
            Self::InputTooLong => "input_too_long",
            Self::VoiceUnknown => "voice_unknown",
        }
    }
}

/// A borrowed refusal whose original owner remains in its construction body.
#[derive(Clone, Copy, Debug)]
pub enum ServingRefusalView<'a> {
    Serving(&'a ServingRefusal),
    Tokenizer(&'a tenta_tokenizer::TokenizerError),
}

impl<'a> ServingRefusalView<'a> {
    pub const fn serving(self) -> Option<&'a ServingRefusal> {
        match self {
            Self::Serving(cause) => Some(cause),
            Self::Tokenizer(_) => None,
        }
    }

    pub const fn tokenizer(self) -> Option<&'a tenta_tokenizer::TokenizerError> {
        match self {
            Self::Tokenizer(cause) => Some(cause),
            Self::Serving(_) => None,
        }
    }

    pub const fn http_status(self) -> u16 {
        match self {
            Self::Serving(cause) => cause.http_status(),
            Self::Tokenizer(_) => 400,
        }
    }
}

impl fmt::Display for ServingRefusalView<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serving(cause) => fmt::Display::fmt(cause, formatter),
            Self::Tokenizer(cause) => write!(formatter, "the tokenizer refused: {cause}"),
        }
    }
}

/// What the serving entry refused, and why.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ServingRefusal {
    /// The request presented no credential at all. There is no anonymous path.
    NoCredentialPresented,
    /// The credential did not verify. The reason is deliberately not carried: it would be a probe
    /// oracle, and the audit record holds the decision without the material.
    CredentialRefused,
    /// The credential verified but is expired against secure time.
    CredentialExpired,
    /// Neither the authoritative policy nor secure time could be read, so nothing new starts.
    PolicySourceUnreachable {
        /// Which of the two was missing.
        subject: &'static str,
    },
    /// This entry already holds an authorization state machine for as many `SecurityContextId`s as
    /// it may. Refused rather than evicted: a context whose machine was taken away would have its
    /// admission and revocation order forked, which is the defect the registry exists to prevent.
    AuthorityRegistryFull { capacity: usize },
    /// Authorization refused, from `tenta-security`'s own vocabulary.
    Authorization(SecurityRefusal),
    /// The request flow refused, from `tenta-request-runtime`'s own vocabulary.
    Flow(StepCommitRefusal),
    /// The JSON reader refused the body, from `tenta-structured-output`'s own vocabulary.
    Body(ConstraintRefusal),

    /// The tenant's rate limit was already spent when this request arrived.
    RateLimitExceeded {
        tenant: u64,
        permitted_in_window: u32,
        window_seconds: u64,
    },
    /// The tenant's quota for the window was already spent.
    QuotaExhausted {
        tenant: u64,
        kind: &'static str,
        requested: u64,
        remaining: u64,
    },
    /// More requests are in flight for this tenant than the tenant may hold.
    ConcurrencyExceeded { tenant: u64, permitted: u32 },
    /// The key and value pool cannot promise this request its worst case, even after every idle
    /// seat gave its blocks back. Not the caller's fault and not forever: it fits when a request in
    /// flight finishes.
    KvPoolExhausted {
        wanted_blocks: usize,
        room_blocks: usize,
    },
    /// **A pool the backend takes a seat from had nothing to give** (ABI 41 group 38
    /// `acquire_seat`, ADR-0067): the seat ids, the key and value blocks, the recurrent-state
    /// pages or the seat's metadata. Nothing was taken. Not the caller's fault and not forever: it
    /// fits when a request in flight finishes, so the request waits at the head of its model's
    /// queue as one waiting for pool blocks does.
    SeatPoolExhausted {
        pool: crate::ports::ExhaustedSeatPool,
    },
    /// **The wait for pool blocks ended** (TF-P02-102): the request waited at the head of its
    /// model's queue and the pool did not promise it a block within the bound. Not the caller's
    /// fault; `expected_secs` is when the first block was expected to free (`None` where the pool
    /// showed no progress to measure), so a client can tell a pool that is draining too slowly from
    /// one that is stuck.
    KvPoolDrainBound {
        waited_secs: u64,
        expected_secs: Option<u64>,
    },
    /// **A step or a prompt word of this request was cut short for want of room after it began** (a backend's
    /// `PARTIAL` whose group 39 record names a shortage, or the wait on a slot or on the staged request): the word
    /// had effects, the seats it named hold nothing of their requests any more, and the request is given up. Not
    /// the caller's fault and not forever: asked again, it is seated as for the first time and waits for its room
    /// at the head of its model's queue. Never read as [`Self::KvPoolExhausted`], which a step that moved nothing
    /// answers and whose seat steps again.
    StepCutForRoom {
        subject: &'static str,
        reason: String,
    },
    /// **A cached prefix this request's prompt begins with is being read back from the disk tier**
    /// (ADR-0054) while other requests run: the request waits at the head of its model's queue, as
    /// one waiting for pool blocks does, and is seated again once the read lands. Not the caller's
    /// fault and not for long.
    PrefixPrefetching { positions: usize },
    /// **A request still prefilling will publish `positions` positions this prompt begins with**
    /// (TF-P02-120): the request waits at the head of its model's queue, as one waiting for a
    /// prefetch does, and is seated again once the leader published (or went), attaching the
    /// prefix instead of prefilling it beside the leader. Not the caller's fault and not for long.
    PrefixLeaderPrefilling { positions: usize },
    /// **The table this model's prompts read their side rows from is on its way from the disk into memory**, sooner than
    /// the rows of the `positions` positions this prompt writes would come one by one: the request waits in its model's
    /// queue, holding nobody behind it, and is seated once the table came. Not the caller's fault and not for long.
    SideTableComing { positions: usize },
    /// **The room this request needs is on its way** (ABI 54, H1 of AMD's tier-move note of 2026-11-17): the exports
    /// of cached prefixes that free `coming_blocks` of the `wanted_blocks` it lacks are in flight to the tier below, the
    /// serve loop collecting them while other requests run. The request waits at the head of its model's queue, as one
    /// waiting for a prefetch does, bounded by the pool's drain deadline, and is seated again once they land; never
    /// the caller's fault and never a client's answer before that deadline.
    TierRoomComing {
        wanted_blocks: usize,
        coming_blocks: usize,
    },
    /// The request's worst case is larger than all the pool can give it: it will not fit when anything
    /// finishes, because nothing else is in the way. Telling it to come back would be false.
    /// `pool_blocks` is the most the pool can give the request: the whole pool at a promise, and on an idle
    /// device the room the pool shows (the serve loop's ended wait), which is less than the pool where blocks
    /// are held by something that gives none (another model's share of the card, a cached prefix the give rule
    /// could not release). The sentence therefore never calls the figure the whole pool.
    ///
    /// `ring_blocks` is the part of `needed_blocks` that is no block of the request's own: what the rings its
    /// prompt streams through are short of (the backend's `records-short ... need=ring`, in this model's blocks),
    /// zero where no ring is short. The sentence names it, so a request refused for its rings is not read as
    /// one whose prompt is that many blocks long. It is a shortfall beside what held the pool when the reserve
    /// was refused, not the rings' size, and it does not fall with the prompt's length: the sentence then
    /// promises nothing of a shorter prompt.
    KvPoolNeverFits {
        needed_blocks: usize,
        pool_blocks: usize,
        ring_blocks: usize,
    },

    /// **The pool holds the request's blocks, and records hold their room** (one RTX 3090, 2026-12-26: "may need 290 blocks
    /// and the pool can give it at most 200" of a pool of 1,976 sent every reader to the blocks): nobody runs, every idle
    /// seat gave what it holds, and the budget the blocks share with recurrent state, rings and a drafter's contexts still
    /// lacks room beside them. A `400`, as [`Self::KvPoolNeverFits`], which is the request larger than the pool.
    KvPoolShortOfRecords {
        needed_blocks: usize,
        room_blocks: usize,
        pool_blocks: usize,
    },

    /// **A request's pictures need more rows than the vision tower's whole pool holds**: refused by name where no other
    /// request's pictures hold any of it, so waiting changes nothing. A `400`, as [`Self::KvPoolNeverFits`].
    PicturesNeverFit {
        wanted_rows: usize,
        pool_rows: usize,
    },

    /// **The device's memory this request needs is held outside this server** (ADR-0013 amendment of 2026-12-05):
    /// the backend's short reservation named the device's live room (`records-short bytes=<N> need=room`), the
    /// request waited at the head of its model's queue up to the drain's bound with nothing of this server left to
    /// give, and the room did not come. Not the request's and not forever (another process gives it back), so a
    /// `503`, never [`Self::KvPoolNeverFits`]'s `400`.
    KvPoolRoomHeldOutside {
        wanted_blocks: usize,
        room_blocks: usize,
        waited_secs: u64,
    },

    /// A configuration key was resolved and no level had declared it. Not a default: a key nobody
    /// declared has no value, and inventing one is the case chapter 40 is written against.
    ConfigurationValueMissing { key: &'static str },
    /// A declared value carried no source. Chapter 40 makes that a configuration error rather than
    /// a value of default priority.
    ConfigurationValueHasNoSource {
        key: &'static str,
        level: &'static str,
    },
    /// A value was declared with a type the key does not hold.
    ConfigurationValueWrongType {
        key: &'static str,
        expected: &'static str,
        found: &'static str,
    },
    /// An override crossed what the capability verifier admits. Refused, never trimmed.
    OverrideExceedsCapability {
        key: &'static str,
        level: &'static str,
        requested: u64,
        admitted: u64,
    },
    /// An override crossed a hard security limit. Refused, never trimmed.
    OverrideExceedsSecurityLimit {
        key: &'static str,
        level: &'static str,
        requested: u64,
        limit: u64,
    },
    /// A level declared the same key twice, so the level does not have one answer.
    ConfigurationLevelDeclaredTwice {
        key: &'static str,
        level: &'static str,
    },

    /// A required field of the request body was absent.
    RequestFieldMissing { field: &'static str },
    /// A field of the request body held the wrong JSON type.
    RequestFieldWrongType {
        field: &'static str,
        expected: &'static str,
    },
    /// A field named a variant this build does not know. Never a default.
    RequestFieldUnknownVariant {
        field: &'static str,
        named: String,
        /// The variants this build does know, **owned since S7**: a deployment that serves several
        /// models lists the names it was started with, and those are read off a command line
        /// rather than written into the binary.
        known: Vec<String>,
    },
    /// A numeric field was outside the range the key admits.
    RequestFieldOutOfRange {
        field: &'static str,
        value: f64,
        lowest: f64,
        highest: f64,
    },
    /// **An encoder input longer than the window its model answers inside** (TF-P02-079 review
    /// MEDIUM-1): input `index` of `field` — an embedding's `input`, or the `documents` a
    /// reranker pairs with its query — tokenized to `tokens`, past `window`.
    ///
    /// Refused whole, before the encode word, and by name: the encode word itself answers a bare
    /// `INVALID`, which reached a client as `500 internal refusal`. A reranker's request is refused
    /// whole too, naming the first document past the window, rather than scored without it — a
    /// ranking that silently drops a document answers a different question. `index` is `None` for
    /// a listwise reranker, whose documents and query are one prompt.
    EncoderInputPastWindow {
        field: &'static str,
        index: Option<usize>,
        tokens: usize,
        window: usize,
    },
    /// The body carried a field this build does not implement.
    ///
    /// **A refusal, and the alternative is worse than it looks.** Until 2026-08-26 a field the
    /// reader did not recognise was simply not read: a request asking for four answers, a tool
    /// call or a logprob was answered `200` with one plain answer and no logprobs, and the client
    /// learned nothing. That is the "accepted and ignored" this tree hunts, and on a wire format
    /// somebody else defines it is the common case rather than an exotic one — the field is legal,
    /// the client is right to send it, and this build cannot do it.
    ///
    /// The name is carried because it is the client's own key: telling it back is not a probe
    /// oracle, it is the one piece of information that turns a `400` into a fix.
    ///
    /// A `String` and not a `&'static str`, unlike every other refusal in this group: those name a
    /// field this build knows about, and this one names a field it does not.
    RequestFieldNotImplemented { field: String },
    /// The request used something this model's chat template has no place for: `tools` for a
    /// template that never reads `tools`, a template variable it never reads. Refused with the
    /// reason rather than answered with the field silently ignored.
    ChatTemplateLacks { field: String, reason: String },
    /// One value was spelled twice, under two names the shape treats as one thing.
    ///
    /// Refused rather than resolved by precedence. The two names exist because one replaced the
    /// other, and a body carrying both is a body whose author does not know which one this server
    /// reads — picking one would answer a question the client did not ask and would answer it
    /// silently, with a budget it may not have meant.
    RequestFieldSpelledTwice {
        field: &'static str,
        also: &'static str,
    },
    /// A field that only means something beside another field, sent without it.
    ///
    /// `stream_options` describes a stream, so on a body that does not ask for one it describes
    /// nothing; refused rather than ignored, as the shape's own server refuses it.
    RequestFieldNeedsAnother {
        field: &'static str,
        needs: &'static str,
    },

    /// The HTTP request line did not parse.
    MalformedRequestLine,
    /// The HTTP version is one this server does not answer on.
    UnsupportedHttpVersion { named: String },
    /// A header line did not parse.
    MalformedHeader { at: usize },
    /// More headers, or a longer header, than the limits admit.
    HeaderLimitExceeded { limit: usize },
    /// A body longer than the limits admit. Checked from `Content-Length` before a byte is read.
    BodyTooLarge { bytes: u64, limit: u64 },
    /// A body was announced and did not arrive whole.
    BodyTruncated { expected: u64, received: u64 },
    /// A body arrived with no `Content-Length`. Chunked transfer is refused rather than guessed at.
    BodyLengthNotDeclared,
    /// **The request did not arrive within its whole-request deadline** (S4d E5, interim): a head
    /// later than its second, or a body slower than the 50 MB/s floor after the first second.
    /// Fail-closed; whatever the body had reserved is given back. `received` of `expected` body
    /// bytes had arrived.
    RequestDeadlineExceeded {
        at: &'static str,
        received: u64,
        expected: u64,
    },
    /// The host's allocator refused the memory for a received body the account had already
    /// funded (S4d E4). Nothing was read into it; the reservation is given back.
    BodyAllocationRefused { bytes: u64 },
    /// The method and target pair names no route this server has.
    NoSuchRoute { method: String, target: String },
    /// `GET /v1/models/{id}` named a model this caller may not use: one the server does not serve
    /// and one that belongs to another tenant are this same refusal.
    ModelNotFound { named: String },
    /// The body was not the media type the route reads.
    UnsupportedMediaType { named: String },
    /// The socket failed. The kind is carried; the `io::Error` is not, because it is not `PartialEq`
    /// and a refusal this crate compares in tests has to be.
    Transport {
        at: &'static str,
        kind: std::io::ErrorKind,
    },
    /// **The client closed its connection before its answer was done**: a cancellation the
    /// client chose, never a failure of this server (the GB10's long cell of 2026-11-24 read
    /// one as `status=500 refusal=internal refusal`, a server error in every harness's count).
    /// Nothing is written for it, the peer being gone; the operator's line carries `499`, the
    /// log convention for a request its client closed.
    ClientDeparted { during: &'static str },

    /// A port the flow needs was not installed. A serving entry with no tokenizer refuses; it does
    /// not tokenize by some other means.
    PortNotInstalled { port: &'static str },
    /// The encoder flow was asked for something only the generation flow has.
    NotAnEncoderRequest { subject: &'static str },
    /// The request asked for a service class this build does not know.
    UnknownServiceClass { named: String },
    /// A text service resolved a graph's version branch.
    TextModelRequired,
    /// A graph service resolved a text model's version branch.
    GraphModelRequired,
    /// ADR-0047's typed content refusal: a body that is not one canonical `TFTRFRM1` v1 frame.
    /// It names no field or offset, and it is never an allocation failure.
    TensorFrame,
    /// **The uploaded image file, refused by `image-decode` v1's rule** (S4d step 4, the
    /// task-level vision amendment): not a JPEG or PNG file (415), past the size or pixel limits
    /// (413), a coding or colour model v1 does not decode (415), malformed or truncated (400), or
    /// a funded buffer the allocator refused (503).
    Image(tenta_tensor_processors::ImageRefusal),
    /// A `multipart/form-data` body that breaks its grammar or the task route's fields: a missing,
    /// repeated or unknown part, a part past its bound, a threshold that is not a decimal.
    Multipart { at: &'static str },
    /// A speech request refused by name (`audio_unreadable`, `audio_too_long`, `audio_too_large`,
    /// `language_unknown`, `model_not_speech`): the client's input, typed so it can act on it.
    Speech { code: SpeechCode },
    /// The named model holds no processor profile for this task route (it serves raw tensors).
    TaskNotServed { task: &'static str },
    /// A host processor stage failed on admitted input: the host's fault, never the client's.
    Processor { rule: &'static str },
    /// **A receiving server is at capacity** (S4d2, PM decisions R5 and B3): every head reader,
    /// every body reader or every large-body slot is taken, or the serving loop did not answer a
    /// reader within its bound. Refused before any body byte: nothing is spent, and the client may
    /// retry.
    ReceiveCapacity { what: &'static str },
    /// **The caller's own receive limit is taken** (S4d2, R2 and B3): its tenant already holds
    /// its readers or its large-body slot. Refused before any body byte: nothing is spent.
    ReceiveTenantBusy { what: &'static str },
    /// **The wait in a receiving server's grant queue ended** (TF-P02-104): the request waited
    /// for a reader, a large-body slot or graph memory and none freed within the bound of the
    /// text server's waiting rule. Nothing was spent. `expected_secs` is when the next release
    /// was expected (`None` where none was measured).
    GraphQueueDrainBound {
        waited_secs: u64,
        expected_secs: Option<u64>,
    },
    /// Every workspace seat of the graph is leased. Refused before admission: nothing is spent,
    /// and the request may be retried.
    GraphSeatsBusy { seats: u32 },
    /// The plugin answered an ordinary, nonterminal `BUSY` to an admitted graph run (ADR-0023).
    /// The request is refunded and may be retried.
    GraphBusy(PluginRefusal),
    /// The host memory an admitted graph run needs (its copies, output buffers and answer) does not
    /// fit the device's graph account beside what is held and reserved now (ADR-0047 §4, S4d).
    /// Nothing was allocated or dispatched; the request is refunded and may be retried.
    GraphMemoryBusy(crate::graph_charges::HostTierRefusal),
    /// **A voice request the device has no room for now** (the review of Spark's Piper slice, 2026-11-19): the backend
    /// answered its ordinary `BUSY` to `synthesize` with a memory reason (a scratch buffer the card cannot give beside
    /// another model's pool or a larger request in flight). Nothing was spoken and nothing is held; the request may be
    /// retried, as a text request the pool has no blocks for is. `reason` is the backend's own sentence.
    SpeechBusy { reason: String },
    /// **A voice request the backend itself answered `INVALID`**: the request is at fault (outside the voice's bounds,
    /// or past what its working set can ever hold, which no retry serves). Answered `400` with the backend's record,
    /// the status the host's own bound on a request's ids already answers. `reason` is the backend's sentence.
    SpeechRequestRefused { reason: String },
    /// The device's graph account recorded a double release and is closed (S4d round 3, F4): no
    /// demand fits it again and waiting never clears it. The host's fault, not the client's; the
    /// request stays counted.
    GraphAccountFaulted(crate::graph_charges::AccountFault),
    /// The plugin refused an admitted graph run with a terminal `BUSY` or any other cause, kept
    /// as it came. The request stays spent.
    GraphRunRefused(PluginRefusal),
    /// The frame does not fit the loaded graph's ports or the bridge envelope.
    GraphRequest { subject: &'static str },
    /// The original source registration refused the graph operation.
    GraphSource(SourceGateRefusal),
    /// The installed graph is not the model the catalog resolved, by `subject`.
    GraphModelMismatch { subject: &'static str },
    /// The host or the plugin broke the run's protocol after admission (a seat of another graph,
    /// a slot past the seats, an answered count or written length that is not the request's).
    /// Not the client's frame: the request stays counted.
    GraphRunFault { subject: &'static str },
    /// An answer of one class was asked for as another (a caller's fault, never a client's).
    WrongAnswerClass { subject: &'static str },
    /// The measurement asked for a metric the emission timeline cannot answer.
    NoEmissionRecorded { subject: &'static str },
    /// A cell was opened for a quantity under a metric that names a different kind of number.
    ///
    /// The pair is checked where the cell is opened, because a cell carries the number one of them
    /// read and the name the other one gives it: a duration admitted under a throughput is a
    /// microsecond count published as tokens per second.
    QuantityIsNotThisMetric {
        quantity: String,
        kind: &'static str,
        metric: &'static str,
        unit: &'static str,
    },
    /// A throughput trial was handed more than one served request.
    ///
    /// `ADR-0003` defines a trial as one full pass — the prefill at the context length and then
    /// the continuation — so a rate has exactly one pass to be a rate of.
    ThroughputTrialIsOnePass { quantity: String, requests: usize },
    /// Two answers of one cell were produced with different hardware under the entry, or one with
    /// hardware and one without.
    DeviceUnderTheEntryChanged { expected: String, found: String },
    /// A phase throughput was asked of a request whose phase produced no token or took no
    /// measurable time.
    PhaseNotMeasured { phase: &'static str },
    /// A host overhead was asked of an interval that is not one commit's.
    ///
    /// The inter-token interval is indexed by `OutputSequence` and the device occupancy is indexed
    /// by `StepId`, and the two are not in bijection: a commit that accepted several speculative
    /// tokens releases several fragments, so all but one of its intervals measure detokenization
    /// while the occupancy measures the whole step. Subtracting the second from the first is not a
    /// small arithmetic error, it is a subtraction between two different series, and the honest
    /// answer is that this interval has no host overhead rather than a number.
    HostOverheadIndexIsNotBijective { sequence: u64, accepted: usize },
    /// The device occupancy of a step exceeded the interval it is subtracted from.
    ///
    /// The two sides came off two instruments, and an occupancy longer than the interval means they
    /// disagree about what one step is. A saturated zero would publish that disagreement as "the
    /// host cost nothing measurable here", which is a measurement nobody took.
    InstrumentsDisagreeAboutTheStep {
        sequence: u64,
        interval_nanos: u128,
        occupancy_nanos: u128,
    },
    /// Telemetry refused the record.
    Telemetry(tenta_telemetry::TelemetryError),

    /// Admission of a model file refused. The subject names which half — the file, its identity
    /// against the profile, or a piece of metadata — and the reason is the format crate's own text.
    ///
    /// The reason is a `String` rather than the format crate's error type because
    /// `tenta_model_formats::GgufError` and `PayloadError` are `Debug` only, and this refusal is
    /// compared in tests.
    ModelAdmissionRefused {
        subject: &'static str,
        reason: String,
    },
    /// A tensor of an admitted model refused: it is absent, its descriptor does not hold what was
    /// asked of it, or a bounded read of it did not finish.
    ModelTensorRefused { tensor: String, reason: String },
    /// The tokenizer refused, from `tenta-tokenizer`'s own vocabulary.
    Tokenizer(tenta_tokenizer::TokenizerError),
    /// The shape a request required of its answer was refused, in the constraint engine's own words.
    ///
    /// A schema, pattern or grammar that this build cannot parse, that crosses a grammar limit, or
    /// that nothing satisfies. It is the client's — it changes the document and it works — and the
    /// engine's own sentence is carried across rather than flattened into a class, because *what*
    /// was wrong with the document is the one thing the client can act on.
    ///
    /// Carried as text for the same reason [`Self::Flow`] is: it is raised where the constraint is
    /// compiled, which is a layer whose error type this enum does not name.
    ResponseFormatRefused { reason: String },
    /// Step 4 refused over the **model file's** own template: this build cannot evaluate the
    /// template the admitted file declares, or the file's declaration is not a template at all.
    ///
    /// Raised only while a model is being admitted, never while a request is being answered —
    /// `ModelDeclaredTemplate::of` renders a probe conversation before it hands the template back,
    /// so a deployment whose model declares a template this build has no constructs for refuses
    /// before it binds a socket rather than answering the first caller `500`.
    ChatTemplateNotRenderable(Box<tenta_templates::TemplateRefusal>),
    /// Step 4 refused over the **request's** conversation, through a template this build has
    /// already proved it can evaluate: an unknown role, a tool turn with no tool, a conversation
    /// past the bound, or an evaluation that spent its sandbox budget on the turns it was given.
    ///
    /// The split from the variant above is by which input produced the refusal, not by a second
    /// taxonomy over `TemplateRefusal`. The same refusal means different things depending on what
    /// was fed in, and the call site is the only place that knows which of the two it had.
    ChatTemplateRefusedTheConversation(Box<tenta_templates::TemplateRefusal>),

    /// The thing that executes a step — a device, a queue, a driver — refused.
    ///
    /// A `String` because the executor is outside this crate and its vocabulary is its own; the
    /// subject names which step asked, so an operator reading the refusal knows whether the prompt
    /// or the continuation stopped.
    ExecutorRefused {
        subject: &'static str,
        reason: String,
    },
    /// The backend or its device is lost or fenced: a plugin step answered `DEVICE_LOST`, its worker
    /// is gone, or the host has poisoned the backend after an earlier loss (TF-P02-113). Not the
    /// client's request: answered `503` with the stable code `device_lost`, never `400`.
    DeviceLost {
        subject: &'static str,
        reason: String,
    },
    /// A decode turn was asked for before the generation span was opened.
    ///
    /// The span of steps 15 to 23 is what `ADR-0003` measures a token rate against, so a step taken
    /// outside it is a step nothing timed. A refusal rather than an implicit open: a driver that
    /// forgot to open the span would otherwise silently produce a request whose generation wall
    /// clock is zero and whose rate is infinite.
    GenerationNotOpen { request: RequestId },
    /// A second request was offered to a seat the backend never declared.
    ///
    /// `admitted` is `ExecutionConcurrencyCapabilities::request_slots`' upper bound — the number
    /// `tenta-device` calls the only source of truth about concurrency — and `asked` is the seat
    /// that would have been taken. This is what a backend that holds one sequence answers when a
    /// second request arrives, and it is the honest answer: the alternative is two requests writing
    /// one key and value cache and neither of them noticing.
    ConcurrencyNotDeclared { admitted: u32, asked: u32 },
    /// Two requests could not share the backend, because sharing it would mix security contexts.
    ///
    /// Raised from `tenta_security::admit_isolation` rather than decided here: the rule that
    /// `SingleSecurityContext` carries exactly one `SecurityContextId` belongs to `tenta-security`,
    /// and a serving core that restated it would be the second copy this tree keeps paying for.
    IsolationRefusedTheSeat { reason: String },
    /// The encode word was given a seat that holds positions (ADR-0043): the backend answered the
    /// retryable `BUSY` and ran nothing (TF-P02-079 review M2). The encoder port tries the next
    /// free seat; this reaches a client only when every free seat it was lent is held.
    EncoderSeatHeld { slot: u32 },
    /// **The device's one budget cannot back an encode pass now** (AMD's `EncodeRoomShort`, a `memory` reason in group 39:
    /// other workspaces on the card hold the room): no other seat helps, since every seat draws on the one budget, so the
    /// request waits for room as a request waiting for blocks does and is refused only past that wait. `detail` is the
    /// backend's record.
    EncoderRoomShort { detail: String },
    /// **A verify round had more runs of more than one token than the backend holds verify
    /// lanes** (ADR-0050 amendment of 2026-10-28): refused before any seat moved, by the host's
    /// own count or the backend's retryable `BUSY` (the NVIDIA engine's `VerifyLanesFull`). The
    /// runtime offers the round again with fewer runs; it reaches no client.
    VerifyLanesFull { lanes: usize },
    /// A generation request named a model that answers encoder requests only — an embedding model
    /// or a cross-encoder (TF-P02-079 review LOW-7). Refused at step 2, before anything is run.
    GenerationNotServed { model: String },
    /// The scheduler was asked for a grant and refused.
    ///
    /// A `String` for the same reason [`Self::ExecutorRefused`] carries one: `tenta-scheduler`'s
    /// refusal vocabulary is its own, and copying its variants here would be a second enum to keep
    /// in agreement by hand.
    SchedulerRefused {
        subject: &'static str,
        reason: String,
    },
    /// The executor answered a step with a row that is not the shape the step asked for.
    ExecutorRowRefused {
        subject: &'static str,
        expected: usize,
        answered: usize,
    },
    /// The prompt framing configuration named an ordinal this build has no framing for.
    ///
    /// A refusal rather than the nearest form. `AddedTokens::AsModelDeclares` and
    /// `AddedTokens::None` change the tokens the model reads, and picking one for a value nobody
    /// wrote is exactly the guess chapter 40 forbids.
    UnknownPromptFraming { ordinal: u64 },
    /// The ordered output transform program this request asked for could not be built.
    ///
    /// The reason is `tenta-processors`' own, carried through as text rather than re-encoded: a
    /// temperature that is not a finite non-negative number, a nucleus mass outside `(0, 1]`, a
    /// selection method this build declares but does not implement, or a stage order chapter 21
    /// does not admit. A request whose sampling configuration this build cannot honour is refused
    /// here, at admission, and never quietly answered greedily.
    SamplingProgramRefused { reason: String },
    /// The deployment's declared reasoning span was not one.
    ///
    /// **Not a client's refusal.** It is raised where a composition root parses what an operator
    /// wrote — `tenta serve --reasoning`, or the equivalent in a configuration file — and it is
    /// raised before a socket is bound, so no request ever sees it. It is in this enum rather than
    /// in a second error type because the parse belongs to this crate, which is where the span is
    /// defined.
    ReasoningSpanRefused { reason: &'static str },
}

impl fmt::Display for ServingRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SamplingProgramRefused { reason } => write!(
                formatter,
                "the ordered output transform program this request asked for was refused: {reason}"
            ),
            Self::ReasoningSpanRefused { reason } => {
                write!(formatter, "the declared reasoning span {reason}")
            }
            Self::NoCredentialPresented => {
                formatter.write_str("no credential was presented, and there is no anonymous path")
            }
            Self::CredentialRefused => formatter.write_str("the credential did not verify"),
            Self::CredentialExpired => {
                formatter.write_str("the credential is expired against secure time")
            }
            Self::PolicySourceUnreachable { subject } => {
                write!(formatter, "{subject} is unreachable, so no new work starts")
            }
            Self::AuthorityRegistryFull { capacity } => write!(
                formatter,
                "this entry already holds an authorization state machine for {capacity} security                  contexts, which is all it may"
            ),
            Self::Authorization(refusal) => write!(formatter, "authorization refused: {refusal}"),
            Self::Flow(refusal) => write!(formatter, "the request flow refused: {refusal}"),
            Self::Body(refusal) => write!(formatter, "the request body refused: {refusal}"),
            Self::RateLimitExceeded {
                tenant,
                permitted_in_window,
                window_seconds,
            } => write!(
                formatter,
                "tenant {tenant} is over its rate limit of {permitted_in_window} requests per \
                 {window_seconds}s"
            ),
            Self::QuotaExhausted {
                tenant,
                kind,
                requested,
                remaining,
            } => write!(
                formatter,
                "tenant {tenant} asked for {requested} of {kind} and has {remaining} left"
            ),
            Self::ConcurrencyExceeded { tenant, permitted } => write!(
                formatter,
                "tenant {tenant} already holds its {permitted} concurrent requests"
            ),
            // **Zero wanted is "the backend did not say", not "it wanted none".** A step refused
            // across the C ABI carries a status and no number, so the executor that maps it reports
            // the pool's own figure and nothing it would have had to invent (ADR-0034 Stage 3, S4).
            Self::KvPoolExhausted {
                wanted_blocks: 0,
                room_blocks: 0,
            } => formatter.write_str(
                "the key and value pool has no free block and this step could not take one; it \
                 fits when a request in flight finishes",
            ),
            Self::KvPoolExhausted {
                wanted_blocks,
                room_blocks,
            } => write!(
                formatter,
                "the key and value pool has room for {room_blocks} more blocks and this request may \
                 need {wanted_blocks}; it fits when a request in flight finishes"
            ),
            Self::SeatPoolExhausted { pool } => write!(
                formatter,
                "the {} has nothing to give a new seat; it fits when a request in flight finishes",
                pool.name()
            ),
            Self::KvPoolDrainBound {
                waited_secs,
                expected_secs: Some(expected_secs),
            } => write!(
                formatter,
                "the key and value pool freed no block for this request in {waited_secs} s and the \
                 first is expected in {expected_secs} s more, past the longest this request is held; \
                 retry"
            ),
            Self::KvPoolDrainBound {
                waited_secs,
                expected_secs: None,
            } => write!(
                formatter,
                "the key and value pool freed no block for this request in {waited_secs} s and \
                 shows no progress that would free one; retry"
            ),
            Self::StepCutForRoom { subject, reason } => write!(
                formatter,
                "{subject} was cut short for want of room after it began and its request was given up; \
                 retry: {reason}"
            ),
            Self::PrefixPrefetching { positions } => write!(
                formatter,
                "a cached prefix of {positions} positions this prompt begins with is being read \
                 back from the disk; the request is seated once it lands"
            ),
            Self::TierRoomComing {
                wanted_blocks,
                coming_blocks,
            } => write!(
                formatter,
                "{coming_blocks} of the {wanted_blocks} blocks this request needs are being moved to the tier \
                 below; the request is seated once they land"
            ),
            Self::PrefixLeaderPrefilling { positions } => write!(
                formatter,
                "a request in flight is writing {positions} positions this prompt begins with; \
                 the request is seated once they are published"
            ),
            Self::SideTableComing { positions } => write!(
                formatter,
                "the table the {positions} positions of this prompt read their side rows from is on its way \
                 into memory; the request is seated once it came"
            ),
            Self::KvPoolRoomHeldOutside {
                wanted_blocks,
                room_blocks,
                waited_secs,
            } => write!(
                formatter,
                "the device's memory this request needs is held outside this server: the key and value \
                 pool could give it {room_blocks} of the {wanted_blocks} blocks it may need, and none came \
                 in {waited_secs} s; retry once that memory is free"
            ),
            Self::KvPoolNeverFits {
                needed_blocks,
                pool_blocks,
                ring_blocks: 0,
            } => write!(
                formatter,
                "this request may need {needed_blocks} blocks and the key and value pool can give \
                 it at most {pool_blocks}; a shorter prompt or a smaller max_tokens fits, this one \
                 never will"
            ),
            Self::KvPoolNeverFits {
                needed_blocks,
                pool_blocks,
                ring_blocks,
            } => write!(
                formatter,
                "this request may need {needed_blocks} blocks, counting the {ring_blocks} that the \
                 rings its prompt streams through are short of, and the key and value pool can give \
                 it at most {pool_blocks}; a shorter prompt or a smaller max_tokens lowers only the \
                 request's own blocks and a larger pool holds the rings; this one never will"
            ),
            Self::KvPoolShortOfRecords {
                needed_blocks,
                room_blocks,
                pool_blocks: _,
            } if needed_blocks <= room_blocks => write!(
                formatter,
                "this server is short of memory for records, not for key and value blocks: the request's \
                 {needed_blocks} blocks fit, and the records it needs beside them (recurrent state, the rings a longer \
                 prompt streams through, a drafter's contexts) do not, every idle seat's given back; a shorter prompt or a \
                 smaller max_tokens may need no ring, a larger --vram holds both"
            ),
            Self::KvPoolShortOfRecords {
                needed_blocks,
                room_blocks,
                pool_blocks,
            } => write!(
                formatter,
                "this server is short of memory for records, not for key and value blocks: the request may need \
                 {needed_blocks} of the pool's {pool_blocks} blocks, and records (recurrent state, rings, a drafter's \
                 contexts) leave room for {room_blocks}, every idle seat's given back; a shorter prompt or a smaller \
                 max_tokens lowers the blocks alone, a larger --vram holds both"
            ),
            Self::PicturesNeverFit {
                wanted_rows,
                pool_rows,
            } => write!(
                formatter,
                "the pictures of this request leave {wanted_rows} rows and the vision tower has room for {pool_rows}; fewer or \
                 smaller pictures fit, these never will"
            ),
            Self::ConfigurationValueMissing { key } => write!(
                formatter,
                "no level of the hierarchy declares `{key}`, and a key nobody declared has no value"
            ),
            Self::ConfigurationValueHasNoSource { key, level } => write!(
                formatter,
                "`{key}` was declared at level `{level}` with no source recorded"
            ),
            Self::ConfigurationValueWrongType {
                key,
                expected,
                found,
            } => write!(
                formatter,
                "`{key}` holds a {expected} and was declared as a {found}"
            ),
            Self::OverrideExceedsCapability {
                key,
                level,
                requested,
                admitted,
            } => write!(
                formatter,
                "level `{level}` set `{key}` to {requested}, and the capability verifier admits \
                 {admitted}; the override is refused rather than trimmed"
            ),
            Self::OverrideExceedsSecurityLimit {
                key,
                level,
                requested,
                limit,
            } => write!(
                formatter,
                "level `{level}` set `{key}` to {requested}, and the hard limit is {limit}; the \
                 override is refused rather than trimmed"
            ),
            Self::ConfigurationLevelDeclaredTwice { key, level } => write!(
                formatter,
                "level `{level}` declares `{key}` twice, so it does not have one answer"
            ),
            Self::RequestFieldMissing { field } => {
                write!(formatter, "the request has no `{field}`")
            }
            Self::RequestFieldWrongType { field, expected } => {
                write!(formatter, "`{field}` is not {expected}")
            }
            Self::RequestFieldUnknownVariant {
                field,
                named,
                known,
            } => write!(
                formatter,
                "`{field}` names `{named}`, which is not one of {known:?}"
            ),
            Self::RequestFieldOutOfRange {
                field,
                value,
                lowest,
                highest,
            } => write!(
                formatter,
                "`{field}` is {value} and has to be within [{lowest}, {highest}]"
            ),
            Self::RequestFieldNotImplemented { field } => write!(
                formatter,
                "`{field}` is a field this build does not implement, and a request that asked for \
                 it is refused rather than answered without it"
            ),
            Self::EncoderInputPastWindow { .. } => {
                formatter.write_str(&self.context_length_message().unwrap_or_default())
            }
            Self::ChatTemplateLacks { field, reason } => {
                write!(formatter, "`{field}` is refused: {reason}")
            }
            Self::RequestFieldSpelledTwice { field, also } => write!(
                formatter,
                "`{field}` and `{also}` are two spellings of one value and this body carries both, \
                 so it does not have one answer"
            ),
            Self::RequestFieldNeedsAnother { field, needs } => write!(
                formatter,
                "`{field}` only means something when {needs}, and this body does not say so"
            ),
            Self::MalformedRequestLine => formatter.write_str("the request line does not parse"),
            Self::UnsupportedHttpVersion { named } => {
                write!(formatter, "this server does not answer on {named}")
            }
            Self::MalformedHeader { at } => write!(formatter, "header {at} does not parse"),
            Self::HeaderLimitExceeded { limit } => {
                write!(formatter, "the headers are over the {limit} byte limit")
            }
            Self::BodyTooLarge { bytes, limit } => write!(
                formatter,
                "the body announces {bytes} bytes and the limit is {limit}"
            ),
            Self::BodyTruncated { expected, received } => write!(
                formatter,
                "the body announced {expected} bytes and {received} arrived"
            ),
            Self::RequestDeadlineExceeded {
                at,
                received,
                expected,
            } => write!(
                formatter,
                "the request missed its deadline at the {at}: {received} of {expected} body \
                 bytes had arrived"
            ),
            Self::BodyAllocationRefused { bytes } => write!(
                formatter,
                "the host could not allocate a funded body of {bytes} bytes"
            ),
            Self::BodyLengthNotDeclared => formatter.write_str(
                "the body has no Content-Length; chunked transfer is refused rather than guessed",
            ),
            Self::NoSuchRoute { method, target } => {
                write!(formatter, "no route answers {method} {target}")
            }
            Self::ModelNotFound { named } => {
                write!(formatter, "no model `{named}` is served to this caller")
            }
            Self::UnsupportedMediaType { named } => {
                write!(formatter, "this route does not read {named}")
            }
            Self::Transport { at, kind } => write!(formatter, "the socket failed at {at}: {kind}"),
            Self::ClientDeparted { during } => {
                write!(formatter, "the client closed its connection {during}")
            }
            Self::PortNotInstalled { port } => write!(
                formatter,
                "no `{port}` is installed, and this entry does not perform that step by other means"
            ),
            Self::NotAnEncoderRequest { subject } => write!(
                formatter,
                "the encoder flow was asked for {subject}, which only the generation flow has"
            ),
            Self::UnknownServiceClass { named } => {
                write!(
                    formatter,
                    "`{named}` is not a service class this build knows"
                )
            }
            Self::TextModelRequired => {
                formatter.write_str("this text service requires a text model")
            }
            Self::GraphModelRequired => {
                formatter.write_str("this graph service requires a tensor graph model")
            }
            Self::TensorFrame => formatter.write_str("invalid tensor frame"),
            Self::Image(refusal) => write!(formatter, "{refusal}"),
            Self::Multipart { at } => write!(formatter, "invalid multipart form: {at}"),
            Self::Speech { code } => write!(formatter, "speech request refused: {}", code.name()),
            Self::TaskNotServed { task } => {
                write!(formatter, "the named model does not serve `{task}`")
            }
            Self::Processor { rule } => write!(formatter, "a host processor failed: {rule}"),
            Self::ReceiveCapacity { what } => {
                write!(formatter, "the receiving server is at capacity: {what}")
            }
            Self::ReceiveTenantBusy { what } => {
                write!(formatter, "the caller's receive limit is taken: {what}")
            }
            Self::GraphQueueDrainBound {
                waited_secs,
                expected_secs: Some(expected_secs),
            } => write!(
                formatter,
                "no receiving reader or memory freed for this request in {waited_secs} s and the \
                 next is expected in {expected_secs} s more, past the longest this request is \
                 held; retry"
            ),
            Self::GraphQueueDrainBound {
                waited_secs,
                expected_secs: None,
            } => write!(
                formatter,
                "no receiving reader or memory freed for this request in {waited_secs} s and \
                 none is being released; retry"
            ),
            Self::GraphSeatsBusy { seats } => {
                write!(
                    formatter,
                    "every one of the graph's {seats} workspace seats is leased"
                )
            }
            Self::GraphBusy(cause) => write!(formatter, "the graph run was busy: {cause}"),
            Self::SpeechBusy { reason } => write!(
                formatter,
                "the voice has no room for the request now: {reason}"
            ),
            Self::SpeechRequestRefused { reason } => {
                write!(formatter, "the voice refused the request: {reason}")
            }
            Self::GraphMemoryBusy(refusal) => write!(
                formatter,
                "the graph run's {} host bytes do not fit beside {} of {} in use",
                refusal.demand, refusal.charged, refusal.limit
            ),
            Self::GraphAccountFaulted(fault) => write!(
                formatter,
                "the graph account is closed: {} B were given back from its {} figure of {} B",
                fault.bytes, fault.which, fault.figure
            ),
            Self::GraphRunRefused(cause) => write!(formatter, "the graph run was refused: {cause}"),
            Self::GraphRequest { subject } => {
                write!(
                    formatter,
                    "the tensor frame does not fit the graph: {subject}"
                )
            }
            Self::GraphSource(cause) => {
                write!(
                    formatter,
                    "the graph's source operation was refused: {cause:?}"
                )
            }
            Self::GraphModelMismatch { subject } => write!(
                formatter,
                "the installed graph is not the resolved model: {subject}"
            ),
            Self::GraphRunFault { subject } => {
                write!(formatter, "the graph run broke its protocol: {subject}")
            }
            Self::WrongAnswerClass { subject } => formatter.write_str(subject),
            Self::NoEmissionRecorded { subject } => {
                write!(
                    formatter,
                    "no emission was recorded, so there is no {subject}"
                )
            }
            Self::QuantityIsNotThisMetric {
                quantity,
                kind,
                metric,
                unit,
            } => {
                write!(
                    formatter,
                    "`{quantity}` is a {kind} and `{metric}` is counted in {unit}, so a cell of \
                     the one may not be published under the name of the other"
                )
            }
            Self::ThroughputTrialIsOnePass { quantity, requests } => {
                write!(
                    formatter,
                    "a trial of `{quantity}` is one full pass and this one was handed {requests} \
                     requests; the mean of several passes' rates is not their rate"
                )
            }
            Self::DeviceUnderTheEntryChanged { expected, found } => {
                write!(
                    formatter,
                    "this cell's earlier trials ran with {expected} under the entry and this one \
                     ran with {found}"
                )
            }
            Self::PhaseNotMeasured { phase } => {
                write!(
                    formatter,
                    "{phase} produced no token or took no measurable time, so it has no rate"
                )
            }
            Self::HostOverheadIndexIsNotBijective { sequence, accepted } => {
                write!(
                    formatter,
                    "the commit behind output sequence {sequence} accepted {accepted} tokens, so \
                     its interval and one step's device occupancy are not indexed the same way and \
                     their difference is not a host overhead"
                )
            }
            Self::InstrumentsDisagreeAboutTheStep {
                sequence,
                interval_nanos,
                occupancy_nanos,
            } => {
                write!(
                    formatter,
                    "at output sequence {sequence} the device reported {occupancy_nanos} ns of \
                     occupancy inside an interval of {interval_nanos} ns, so the two instruments \
                     disagree about what this step is"
                )
            }
            Self::Telemetry(error) => write!(formatter, "the measurement refused: {error}"),
            Self::ModelAdmissionRefused { subject, reason } => {
                write!(formatter, "{subject} was not admitted: {reason}")
            }
            Self::ModelTensorRefused { tensor, reason } => {
                write!(formatter, "the tensor `{tensor}` {reason}")
            }
            Self::Tokenizer(error) => write!(formatter, "the tokenizer refused: {error}"),
            Self::ResponseFormatRefused { reason } => {
                write!(
                    formatter,
                    "the requested response format was refused: {reason}"
                )
            }
            Self::ChatTemplateNotRenderable(refusal) => write!(
                formatter,
                "the template the model file declares cannot be rendered by this build: {refusal}"
            ),
            Self::ChatTemplateRefusedTheConversation(refusal) => write!(
                formatter,
                "the chat template refused this conversation: {refusal}"
            ),
            Self::ExecutorRefused { subject, reason } => {
                write!(formatter, "the executor refused {subject}: {reason}")
            }
            Self::DeviceLost { subject, reason } => {
                write!(formatter, "the executor refused {subject}: {reason}")
            }
            Self::GenerationNotOpen { request } => write!(
                formatter,
                "request {request:?} was stepped before its generation span was opened"
            ),
            Self::ConcurrencyNotDeclared { admitted, asked } => write!(
                formatter,
                "the backend declared room for {admitted} request(s) at once and was offered seat \
                 {asked}"
            ),
            Self::IsolationRefusedTheSeat { reason } => {
                write!(formatter, "the seat would break isolation: {reason}")
            }
            Self::GenerationNotServed { model } => write!(
                formatter,
                "model `{model}` answers embedding and reranking requests only, not generation"
            ),
            Self::EncoderRoomShort { detail } => write!(
                formatter,
                "the device has no room for this encoder pass now ({detail}); the room other models hold is \
                 asked back, retry"
            ),
            Self::EncoderSeatHeld { slot } => write!(
                formatter,
                "seat {slot} holds positions, and the encode word runs on an empty seat only"
            ),
            Self::VerifyLanesFull { lanes } => write!(
                formatter,
                "a verify round held more multi-token runs than the backend's {lanes} verify lanes"
            ),
            Self::SchedulerRefused { subject, reason } => {
                write!(formatter, "the scheduler refused {subject}: {reason}")
            }
            Self::ExecutorRowRefused {
                subject,
                expected,
                answered,
            } => write!(
                formatter,
                "the executor answered {subject} with {answered} numbers where the vocabulary has \
                 {expected}"
            ),
            Self::UnknownPromptFraming { ordinal } => write!(
                formatter,
                "prompt framing {ordinal} is not one this build has, and there is no default"
            ),
        }
    }
}

impl std::error::Error for ServingRefusal {}

impl From<SecurityRefusal> for ServingRefusal {
    fn from(refusal: SecurityRefusal) -> Self {
        Self::Authorization(refusal)
    }
}

impl From<StepCommitRefusal> for ServingRefusal {
    fn from(refusal: StepCommitRefusal) -> Self {
        Self::Flow(refusal)
    }
}

impl From<ConstraintRefusal> for ServingRefusal {
    fn from(refusal: ConstraintRefusal) -> Self {
        Self::Body(refusal)
    }
}

impl From<tenta_telemetry::TelemetryError> for ServingRefusal {
    fn from(error: tenta_telemetry::TelemetryError) -> Self {
        Self::Telemetry(error)
    }
}

impl From<tenta_tokenizer::TokenizerError> for ServingRefusal {
    fn from(error: tenta_tokenizer::TokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}

/// What the serving entry answers with.
pub type ServingResult<T> = Result<T, ServingRefusal>;

impl ServingRefusal {
    /// **What an answer the socket did not take is counted as**: a client that closed its connection chose so
    /// ([`Self::ClientDeparted`], `499`), any other failure of the socket stays one of this server's. A stream whose client
    /// left behind its last fragment was counted `500` at the closing event (32 clients on two R9700s, 2026-12-27).
    #[must_use]
    pub fn of_an_unwritten_answer(self) -> Self {
        use std::io::ErrorKind::{BrokenPipe, ConnectionAborted, ConnectionReset};
        match self {
            Self::Transport {
                kind: BrokenPipe | ConnectionReset | ConnectionAborted,
                ..
            } => Self::ClientDeparted {
                during: "before the end of its answer was written",
            },
            refusal => refusal,
        }
    }

    /// The HTTP status this refusal is answered with.
    ///
    /// Exhaustive over the enum, with no wildcard: a variant added later has to be given a status
    /// deliberately rather than inheriting `500` from a `_` arm.
    #[must_use]
    pub const fn http_status(&self) -> u16 {
        match self {
            Self::NoCredentialPresented | Self::CredentialRefused | Self::CredentialExpired => 401,
            Self::Authorization(_) => 403,
            Self::PolicySourceUnreachable { .. } | Self::AuthorityRegistryFull { .. } => 503,
            // The device, not the request: a client error class would send the caller to change
            // something it did not get wrong (TF-P02-113).
            Self::DeviceLost { .. }
            | Self::Flow(StepCommitRefusal::ExecutorDeviceLost { .. }) => 503,
            // the device's memory is held outside this server: unavailable now, not the request's fault
            Self::KvPoolRoomHeldOutside { .. } => 503,
            Self::RateLimitExceeded { .. }
            | Self::QuotaExhausted { .. }
            | Self::ConcurrencyExceeded { .. }
            // The pool is full of requests in flight: come back, it will not be full for long. A
            // `400` — what a refusal inside the flow answered — tells the client its request was
            // wrong, and the card's first small-pool run answered exactly that.
            | Self::KvPoolExhausted { .. }
            // a step the backend refused with no effect: the pool's room, short now
            | Self::Flow(StepCommitRefusal::ExecutorBusy { .. })
            // a step cut short for want of room after it began: the request is given up, and fits when asked again
            | Self::StepCutForRoom { .. }
            | Self::Flow(StepCommitRefusal::ExecutorCutForRoom { .. })
            | Self::SeatPoolExhausted { .. }
            | Self::KvPoolDrainBound { .. }
            | Self::PrefixPrefetching { .. }
            | Self::PrefixLeaderPrefilling { .. }
            | Self::SideTableComing { .. }
            | Self::TierRoomComing { .. }
            // Both of these say "not together, not now" rather than "not ever": a backend that
            // declared one seat will take this request as soon as the seat is free, and two
            // contexts a `SingleSecurityContext` device cannot mix can each be served on their
            // own. `429` is the status that tells a client to come back, which is the true answer;
            // `503` would say the deployment is down and `403` would say the request is not
            // allowed, and neither is what happened.
            | Self::ConcurrencyNotDeclared { .. }
            | Self::IsolationRefusedTheSeat { .. }
            // every seat the encoder was lent holds a request's positions: come back
            | Self::EncoderSeatHeld { .. }
            | Self::EncoderRoomShort { .. }
            // every verify lane holds a pending run: a commit frees one
            | Self::VerifyLanesFull { .. }
            // a graph seat or an ordinary plugin BUSY clears by waiting; nothing was spent
            | Self::GraphSeatsBusy { .. }
            | Self::GraphBusy(_)
            // a run's host memory clears when another run or load gives its reservation back
            | Self::GraphMemoryBusy(_)
            // a voice's scratch clears when the request or the pool holding the device's room gives it back
            | Self::SpeechBusy { .. }
            // the caller's own readers or large-body slot clear when its uploads finish
            | Self::ReceiveTenantBusy { .. }
            // the wait for a reader or graph memory ended; come back
            | Self::GraphQueueDrainBound { .. } => 429,
            // the server as a whole is out of receiving capacity (RFC 9110 §15.6.4)
            Self::ReceiveCapacity { .. } => 503,
            // the client's own request, as the backend read it
            Self::SpeechRequestRefused { .. } => 400,
            Self::BodyTooLarge { .. } => 413,
            Self::Speech { code } => match code {
                SpeechCode::AudioTooLong
                | SpeechCode::AudioTooLarge
                | SpeechCode::InputTooLong => 413,
                SpeechCode::AudioUnreadable => 415,
                SpeechCode::LanguageUnknown
                | SpeechCode::ModelNotSpeech
                | SpeechCode::ResponseFormatUnknown
                | SpeechCode::PromptUnencodable
                | SpeechCode::InputInvalid
                | SpeechCode::PhonemizerUnavailable
                | SpeechCode::VoiceUnknown => 400,
            },
            Self::Image(refusal) => match refusal {
                tenta_tensor_processors::ImageRefusal::NotAnImage
                | tenta_tensor_processors::ImageRefusal::Unsupported(_) => 415,
                tenta_tensor_processors::ImageRefusal::EncodedTooLarge { .. }
                | tenta_tensor_processors::ImageRefusal::Extent { .. } => 413,
                tenta_tensor_processors::ImageRefusal::Malformed(_) => 400,
                tenta_tensor_processors::ImageRefusal::Allocation { .. } => 503,
            },
            // The client was too slow for the interim floor (S4d E5): it may send faster.
            Self::RequestDeadlineExceeded { .. } => 408,
            // The host, not the request: the account had room and the allocator did not.
            Self::BodyAllocationRefused { .. } => 503,
            Self::UnsupportedMediaType { .. } => 415,
            Self::NoSuchRoute { .. } | Self::ModelNotFound { .. } => 404,
            // never sent: there is no peer to send it to. It is the figure of the operator's line.
            Self::ClientDeparted { .. } => 499,
            Self::UnsupportedHttpVersion { .. } => 505,
            // A composition-time refusal that no request can reach: the span is parsed before the
            // socket is bound, so this status exists to satisfy the exhaustive match rather than to
            // be sent. `500` is the truthful one of the available answers — nothing a client did.
            Self::ReasoningSpanRefused { .. }
            | Self::ConfigurationValueMissing { .. }
            | Self::ConfigurationValueHasNoSource { .. }
            | Self::ConfigurationValueWrongType { .. }
            | Self::ConfigurationLevelDeclaredTwice { .. }
            | Self::PortNotInstalled { .. }
            | Self::Transport { .. }
            | Self::NoEmissionRecorded { .. }
            | Self::QuantityIsNotThisMetric { .. }
            | Self::ThroughputTrialIsOnePass { .. }
            | Self::DeviceUnderTheEntryChanged { .. }
            | Self::PhaseNotMeasured { .. }
            | Self::HostOverheadIndexIsNotBijective { .. }
            | Self::InstrumentsDisagreeAboutTheStep { .. }
            | Self::ModelAdmissionRefused { .. }
            | Self::ModelTensorRefused { .. }
            | Self::ExecutorRefused { .. }
            | Self::GenerationNotOpen { .. }
            | Self::SchedulerRefused { .. }
            | Self::ExecutorRowRefused { .. }
            | Self::UnknownPromptFraming { .. }
            // The input was the deployment's model file, not anything the caller sent. Telling a
            // client its request was bad would send it to change something it did not get wrong.
            | Self::ChatTemplateNotRenderable(_)
            | Self::GraphRunRefused(_)
            | Self::GraphAccountFaulted(_)
            | Self::GraphSource(_)
            | Self::GraphModelMismatch { .. }
            | Self::GraphRunFault { .. }
            | Self::Processor { .. }
            | Self::WrongAnswerClass { .. }
            | Self::Telemetry(_) => 500,
            Self::Flow(_)
            | Self::Body(_)
            | Self::OverrideExceedsCapability { .. }
            | Self::OverrideExceedsSecurityLimit { .. }
            | Self::RequestFieldMissing { .. }
            | Self::RequestFieldWrongType { .. }
            | Self::RequestFieldUnknownVariant { .. }
            | Self::RequestFieldOutOfRange { .. }
            | Self::EncoderInputPastWindow { .. }
            | Self::RequestFieldNotImplemented { .. }
            | Self::RequestFieldSpelledTwice { .. }
            | Self::RequestFieldNeedsAnother { .. }
            | Self::ChatTemplateLacks { .. }
            | Self::MalformedRequestLine
            | Self::MalformedHeader { .. }
            | Self::HeaderLimitExceeded { .. }
            | Self::BodyTruncated { .. }
            | Self::BodyLengthNotDeclared
            | Self::NotAnEncoderRequest { .. }
            // the request asked this model for something it does not do
            | Self::GenerationNotServed { .. }
            | Self::Tokenizer(_)
            // The conversation is the request's, and a caller that sends a role this build has no
            // rendering for, or a conversation past the bound, changes the request and it works.
            | Self::ChatTemplateRefusedTheConversation(_)
            // The request named a sampling configuration this build cannot honour — a nucleus
            // mass outside `(0, 1]`, a negative temperature, a selection method that is declared
            // and not implemented. The caller changes the request and it works, so it is theirs.
            | Self::SamplingProgramRefused { .. }
            // The document a request asked its answer to be shaped by is the request's. An
            // unparseable schema, a pattern past a grammar limit and a grammar nothing satisfies
            // are all "change the document and it works", so they are the caller's.
            | Self::ResponseFormatRefused { .. }
            // A request larger than the whole pool is changed and it works, and waiting does
            // nothing — the one pool refusal that is the request's, not the moment's.
            | Self::KvPoolNeverFits { .. }
            | Self::KvPoolShortOfRecords { .. }
            | Self::PicturesNeverFit { .. }
            | Self::UnknownServiceClass { .. }
            | Self::TextModelRequired
            | Self::GraphModelRequired
            | Self::TensorFrame
            | Self::Multipart { .. }
            | Self::TaskNotServed { .. }
            | Self::GraphRequest { .. } => 400,
        }
    }

    /// **The stable machine-readable code a refusal carries beside its status**, `None` for the
    /// refusals that have none. Today one: `device_lost`, for a backend or device that is lost or
    /// fenced (TF-P02-113), so a client of a stream whose head already went out as `200` can still
    /// tell a server-side failure from its own mistake.
    #[must_use]
    pub const fn machine_code(&self) -> Option<&'static str> {
        match self {
            Self::DeviceLost { .. } | Self::Flow(StepCommitRefusal::ExecutorDeviceLost { .. }) => {
                Some("device_lost")
            }
            Self::ModelNotFound { .. } => Some("model_not_found"),
            _ => None,
        }
    }

    /// The short reason a client is told, with nothing in it that a probe could learn from.
    ///
    /// The wildcard below is over `u16`, not over a closed enum: every refusal reaches here through
    /// [`Self::http_status`], which *is* exhaustive over the enum with no wildcard, so a variant
    /// added later is caught there rather than falling through here.
    #[must_use]
    pub const fn public_reason(&self) -> &'static str {
        if matches!(self, Self::ModelNotFound { .. }) {
            return "no such model";
        }
        match self.http_status() {
            401 => "unauthenticated",
            403 => "forbidden",
            404 => "no such route",
            408 => "request timeout",
            413 => "payload too large",
            415 => "unsupported media type",
            429 => "too many requests",
            499 => "client closed request",
            503 => "unavailable",
            505 => "http version not supported",
            500 => "internal refusal",
            _ => "bad request",
        }
    }

    /// **The one refusal a client is told the bound of: a context window** (TF-P02-079 review
    /// MEDIUM-1), as `context length exceeded: …` naming the input and both numbers; `None` for
    /// every other refusal, whose client message stays [`Self::public_reason`].
    ///
    /// **Why this one discloses a number.** The window is a property of the model the client chose,
    /// printed at start-up beside its name (`context_window=`), and the same figure every OpenAI
    /// client is told by this refusal's code, `context_length_exceeded`. It names no tenant, no
    /// quota and no level of this deployment's configuration, which is what [`Self::public_reason`]
    /// keeps from a probe. Without it a client whose input is too long can only bisect its input.
    #[must_use]
    pub fn context_length_message(&self) -> Option<String> {
        match self {
            Self::EncoderInputPastWindow {
                field,
                index,
                tokens,
                window,
            } => Some(match index {
                Some(index) => format!(
                    "context length exceeded: `{field}` {index} is {tokens} tokens and this \
                     model reads at most {window} tokens an input"
                ),
                None => format!(
                    "context length exceeded: the `{field}` render to {tokens} tokens and this \
                     model reads at most {window} tokens an input"
                ),
            }),
            // **and a generation's prompt past its served window** (the 3090, 2026-11-16: a client sent 263,239 tokens
            // against 262,144 and was told only `bad request`): the same disclosure, the window being the model's own
            Self::Flow(StepCommitRefusal::PromptLengthRefused { tokens, limit }) if *tokens > 0 => {
                Some(format!(
                    "context length exceeded: the prompt is {tokens} tokens and this model's window \
                     is {limit} tokens"
                ))
            }
            _ => None,
        }
    }

    /// **The plugin's own reason, for the client of a request the plugin refused** (ABI 42, group
    /// 39). The record is a closed code name and at most 256 bytes of backend-authored text on one
    /// line (`execute.rs`, `explained`): a fact about the model and card the client chose (a format,
    /// a width, a memory figure), never a tenant, a quota or a path. Without it a client whose
    /// request the plugin cannot serve is told only `internal refusal`. `None` for every refusal that
    /// carries no record, and the executor's own sentence is never part of the message.
    #[must_use]
    pub fn plugin_reason_message(&self) -> Option<String> {
        let (said, reason) = match self {
            Self::ExecutorRefused { reason, .. } => {
                ("the model's executor refused the request", reason)
            }
            // a voice request the device has no room for now: the same record, under what the client may do about it
            Self::SpeechBusy { reason } => {
                ("the voice has no room for the request now; retry", reason)
            }
            Self::SpeechRequestRefused { reason } => ("the voice refused the request", reason),
            _ => return None,
        };
        let (_, record) = reason.rsplit_once(" (reason ")?;
        Some(format!("{said} (reason {record}"))
    }

    /// **The pool's own figures, for the client of a request the key and value pool could not
    /// take.**
    ///
    /// A `429` that says only "too many requests" is what a rate limit says, and a client (or an
    /// owner reading a browser console) cannot tell it from a full pool. The numbers are blocks of
    /// the cache the client's own model runs on, printed at start-up; they name no tenant and no
    /// policy. `None` for every other refusal.
    #[must_use]
    pub fn pool_message(&self) -> Option<String> {
        match self {
            Self::KvPoolExhausted { .. }
            | Self::SeatPoolExhausted { .. }
            | Self::KvPoolDrainBound { .. }
            | Self::KvPoolRoomHeldOutside { .. }
            | Self::KvPoolNeverFits { .. }
            | Self::KvPoolShortOfRecords { .. }
            | Self::PicturesNeverFit { .. } => Some(self.to_string()),
            // the backend's own record stays in the log: the client is told the fact and what to do
            Self::StepCutForRoom { .. }
            | Self::Flow(StepCommitRefusal::ExecutorCutForRoom { .. }) => Some(
                "the key and value pool had no room for a step of this request after the step began, and \
                 the request was given up; retry"
                    .to_owned(),
            ),
            _ => None,
        }
    }

    /// **The reason a request's use of a template feature is refused, which the client is told.**
    /// It names the client's own field and a fact about the model it chose (its template does not
    /// read the field); `None` for every other refusal.
    #[must_use]
    pub fn template_support_message(&self) -> Option<String> {
        match self {
            Self::ChatTemplateLacks { field, reason } => Some(format!(
                "`{field}` cannot be used with this model: {reason}"
            )),
            _ => None,
        }
    }

    /// **How many seconds a client is told to wait, when this refusal clears by waiting.**
    ///
    /// `Retry-After` on the answer, the owner's decision for a key and value cache that runs out
    /// while a request is in flight (ADR-0034 Stage 3 disposition, Q8): the pool is full of requests
    /// that are finishing, so the honest answer is "come back", and a `429` with no header leaves
    /// the client to guess how long.
    ///
    /// **One second, because that is the timescale of the thing being waited for** — one request in
    /// flight completing — and because a header this server cannot keep is worse than none: nothing
    /// here reserves the room, so the number is an invitation to retry and not a promise. The other
    /// `429`s carry no header: a rate window, a tenant's concurrency and an isolation refusal each
    /// clear on their own schedule, which this variant does not know, and inventing one for them
    /// would be this code guessing on a policy's behalf.
    #[must_use]
    pub const fn retry_after_seconds(&self) -> Option<u32> {
        match self {
            Self::KvPoolExhausted { .. }
            | Self::SeatPoolExhausted { .. }
            | Self::KvPoolDrainBound { .. }
            | Self::StepCutForRoom { .. }
            | Self::Flow(StepCommitRefusal::ExecutorCutForRoom { .. })
            | Self::PrefixPrefetching { .. }
            | Self::PrefixLeaderPrefilling { .. }
            | Self::SideTableComing { .. }
            | Self::TierRoomComing { .. } => Some(1),
            // One graph seat or one ordinary plugin BUSY clears when one run completes.
            Self::GraphSeatsBusy { .. } | Self::GraphBusy(_) | Self::GraphMemoryBusy(_) => Some(1),
            Self::SpeechBusy { .. } => Some(1),
            // A reader or a slot clears when one upload completes (S4d2, R5).
            Self::ReceiveCapacity { .. }
            | Self::ReceiveTenantBusy { .. }
            | Self::GraphQueueDrainBound { .. } => Some(1),
            _ => None,
        }
    }
}
