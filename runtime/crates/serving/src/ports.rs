// =============================================================================
// File: ports.rs
// Description: The contracts the serving entry drives and does not implement: the chat template,
//              the tokenizer, the model catalogue, the flow runtime and the encoder.
// Example: impl PromptEncoder for MyTokenizer { .. }
// =============================================================================

//! Twenty-six steps, and not all of them are this card's algorithm. Step 4 is `TF-P02-022`'s chat
//! template, step 5 is `TF-P02-033`'s tokenizer, and steps 7 to 25 are `TF-P02-019`'s request flow
//! over `TF-P02-020`'s scheduler and whichever backend is under it.
//!
//! This module is where those meet the entry, and the shape of every one of them is the same:
//! **the entry drives the step and refuses when nothing is installed to perform it.** There is no
//! default renderer, no fallback tokenizer and no "if no encoder is configured, split on spaces".
//! `ServingRefusal::PortNotInstalled` names the port, and that is the whole behaviour.
//!
//! ## Why these are ports rather than dependencies
//!
//! `ADR-0004` point 7 makes any direct edge from `runtime/tools/tenta` to a crate the serving core
//! reaches a hard error, because such an edge is a second road round the entry. The binary
//! legitimately needs `tenta-model-formats` and `tenta-cache` for its own startup and its own device
//! instrument, so the core must not reach them — and it does not, because the template, the
//! tokenizer, the catalogue and the flow arrive here as traits and the composition root wires the
//! concrete crates in. The consequence is written down plainly in the card's evidence rather than
//! discovered later: this crate performs no encoding and renders no template.

use crate::auth::CredentialVerifier;
use crate::error::{ServingRefusal, ServingResult};
use crate::execute::BatchedStep;
use std::sync::Arc;
use std::time::Duration;
use tenta_core_types::{
    ContentHash, DeviceAttestation, PlanEpoch, SecurityContextId, StepDurabilityClass, TenantId,
};
use tenta_device::plugin::graph::graph_snapshot_hash;
use tenta_device::plugin::repr::{ContentHashRepr, ProfileRefRepr};
use tenta_device::plugin::{PluginRefusal, PluginResult};
use tenta_executor::slot::RequestSlotId;
use tenta_model_runtime::OnnxGraphArtifact;
use tenta_request_runtime::flow::RequestFlow;
use tenta_request_runtime::intake::{AcceptedRequest, PinnedVersions, RequestedResources};
use tenta_request_runtime::store::StepCommitStore;
use tenta_request_runtime::stub::FlowBackend;
use tenta_request_runtime::{StepCommitRefusal, StepCommitResult};
use tenta_security::AuthorizationStateMachine;
pub use tenta_tokenizer::PromptText;

/// One turn of the conversation, exactly as it arrived.
///
/// The role is a string on purpose. This crate does not own the role vocabulary — `tenta-templates`
/// does, and its `ChatRole::require` refuses a name it does not know — so carrying a parsed role
/// here would be a second vocabulary that has to be kept in step with the first. The refusal for an
/// unknown role happens in the renderer, and `unknown_role_is_refused_by_the_renderer` is the test
/// that the entry propagates it rather than substituting a default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptTurn {
    pub role: String,
    pub content: String,
    /// For a `tool` turn, the function whose result this is.
    pub tool_name: Option<String>,
    /// Client-provided ID of the call this tool result answers.
    pub tool_call_id: Option<String>,
    /// For an `assistant` turn, the function calls it made.
    pub tool_calls: Vec<tenta_templates::ToolCall>,
    /// For an `assistant` turn, what the model thought before it answered, as this server's own answer carried it.
    pub reasoning: Option<String>,
    /// The images this turn carries, each at a byte offset of [`Self::content`] (on a character
    /// boundary, in order). The bytes are the encoded file the client sent; the template writes
    /// the model's own markup where an image goes (ADR-0065 §6).
    pub images: Vec<TurnImage>,
}

/// One image of a turn: where it stands in the turn's text and the file the client sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnImage {
    pub offset: usize,
    pub bytes: Vec<u8>,
}

impl PromptTurn {
    #[must_use]
    pub fn of(role: &str, content: &str) -> Self {
        Self {
            role: role.to_owned(),
            content: content.to_owned(),
            tool_name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
            images: Vec::new(),
        }
    }

    /// A tool result, naming the function that produced it.
    #[must_use]
    pub fn tool_result(name: &str, content: &str) -> Self {
        Self {
            tool_name: Some(name.to_owned()),
            ..Self::of("tool", content)
        }
    }

    /// An assistant turn that called functions.
    #[must_use]
    pub fn assistant_calling(content: &str, calls: Vec<tenta_templates::ToolCall>) -> Self {
        Self {
            tool_calls: calls,
            ..Self::of("assistant", content)
        }
    }
}

/// What a request asks of the chat template beyond its conversation: the functions it declares and
/// the template variables it sets.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderContext<'a> {
    /// Output constraint, for formats that encode the schema in the prompt as well.
    /// The sampler enforces it independently of the template and its variables.
    pub response_format: Option<&'a tenta_request_runtime::intake::ResponseFormat>,
    pub tools: &'a [tenta_templates::TemplateData],
    pub variables: &'a [(String, tenta_templates::TemplateData)],
}

impl RenderContext<'_> {
    /// Whether the request asks nothing of the template beyond its conversation.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty() && self.variables.is_empty()
    }
}

/// Step 4 of chapter 38.1: the chat template.
pub trait ChatTemplateRenderer {
    /// Renders the conversation into the text the tokenizer will see.
    ///
    /// **Which bytes are the template's and which are the conversation's is part of the answer.**
    /// The template writes the model's control markers; every turn's content — whatever its role,
    /// a system prompt and a tool result included — is a client's text, and goes into the prompt
    /// with [`PromptText::push_content`] so step 5 encodes a marker spelled in it as text. A
    /// renderer that cannot tell the two apart refuses rather than handing the content over as
    /// markup.
    fn render(&self, turns: &[PromptTurn]) -> ServingResult<PromptText>;

    /// The same, for a request that also declares tools or sets template variables. A renderer
    /// that has no template to carry them refuses by name rather than answering without them.
    fn render_with(
        &self,
        turns: &[PromptTurn],
        context: &RenderContext<'_>,
    ) -> ServingResult<PromptText> {
        if let Some(field) = (!context.tools.is_empty())
            .then_some("tools")
            .or_else(|| context.variables.first().map(|(name, _)| name.as_str()))
        {
            return Err(ServingRefusal::ChatTemplateLacks {
                field: field.to_owned(),
                reason: "this deployment frames prompts without a chat template, so there is no \
                         place for it"
                    .to_owned(),
            });
        }
        self.render(turns)
    }

    /// **The same conversation rendered without its generation prompt**, or `None` where the renderer has no
    /// template that writes one (a raw road: the caller's text is the prompt). What the entry measures a prompt's
    /// STABLE prefix against: the part a following turn's prompt begins with, which is at most what both
    /// renderings share. The template writes it; nothing is searched for in the text or the tokens.
    fn render_without_generation_prompt(
        &self,
        _turns: &[PromptTurn],
        _context: &RenderContext<'_>,
    ) -> ServingResult<Option<PromptText>> {
        Ok(None)
    }

    /// How this template has the model write a function call: no form a renderer without a template knows.
    fn call_format(&self) -> crate::tool_calls::CallFormat {
        crate::tool_calls::CallFormat::default()
    }

    /// Whether a request with this context asks for no thinking of a template that has nothing to say so by: the server then
    /// ends the thought, or begins the reply, at the prompt's end.
    fn closes_the_thought(&self, _context: &RenderContext<'_>) -> bool {
        false
    }

    /// The version of the template this render used. Part of what step 3 pins.
    fn template_version(&self) -> ContentHash;
}

/// Step 5 of chapter 38.1: tokenization and modality preprocessing.
pub trait PromptEncoder {
    /// Turns a prepared prompt into the token identifiers the model reads.
    ///
    /// The model's control markers are parsed in the prompt's markup and never in its content (see
    /// [`PromptText`]): a caller that encodes a client's text builds it with
    /// [`PromptText::content`], and only text the deployment itself wrote is
    /// [`PromptText::markup`].
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>>;

    /// The version of the tokenizer this encoding used. Part of what step 3 pins.
    fn tokenizer_version(&self) -> ContentHash;

    /// The id of the token this exact spelling is, or nothing when the vocabulary holds none (or
    /// the encoder cannot say). The host reads the image placeholder id of a model from it
    /// (ADR-0065 §4); the default knows no token.
    fn token_id_of(&self, _spelling: &str) -> Option<u32> {
        None
    }

    /// **How many of `tokens`, this encoder's own encoding of `rendered`, end at or under `bytes` of it**; `None`
    /// where the encoder cannot say (the default) or its tokens do not decode to the text byte for byte (a
    /// vocabulary that normalises what it reads). An encoder answers by decoding the tokens in order and holding
    /// every piece to the rendered bytes at its place (`crate::entry::tokens_within`), so a token that straddles
    /// `bytes` is not counted and nothing is encoded a second time. What the entry reads a prompt's stable prefix
    /// from (`crate::entry::stable_prefix_of`).
    fn tokens_ending_within(
        &self,
        _tokens: &[u32],
        _rendered: &str,
        _bytes: usize,
    ) -> Option<usize> {
        None
    }
}

/// Graph versions derived from a completed B3 artifact and the deployment's declared processors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphPinnedVersions {
    artifact: ContentHash,
    snapshot: ContentHash,
    processors: ContentHash,
    configuration: ContentHash,
}

impl GraphPinnedVersions {
    /// Derives the existing load snapshot without granting model or source ownership.
    pub fn from_artifact(
        artifact: &OnnxGraphArtifact<'_>,
        processors: ContentHash,
        configuration: ContentHash,
    ) -> PluginResult<Self> {
        let identity = ContentHashRepr::of(artifact.identity())?;
        let profile = artifact.profile();
        let profile = ProfileRefRepr::new(
            &profile.name,
            profile.version,
            ContentHashRepr::of(&profile.body_hash)?,
            ContentHashRepr::of(&profile.schema_ref)?,
        )?;
        let length =
            u64::try_from(artifact.head().len()).map_err(|_| PluginRefusal::MalformedBuffer {
                function: tenta_device::plugin::groups::GroupFunction::BeginGraphLoad,
            })?;
        let snapshot = graph_snapshot_hash(
            &identity,
            length,
            &profile,
            &ContentHashRepr::of(artifact.signature())?,
        )
        .to_hash()?;
        Ok(Self {
            artifact: artifact.identity().clone(),
            snapshot,
            processors,
            configuration,
        })
    }

    /// The pins of a graph the session actually loaded and sealed (D2): its load-derived artifact
    /// identity and snapshot, plus the deployment's declared processor and configuration
    /// identities. The same values [`Self::from_artifact`] derives from the completed B3 artifact.
    #[must_use]
    pub fn from_loaded(
        graph: &crate::graph::LoadedGraph,
        processors: ContentHash,
        configuration: ContentHash,
    ) -> Self {
        Self {
            artifact: graph.artifact().clone(),
            snapshot: graph.snapshot().clone(),
            processors,
            configuration,
        }
    }

    /// The same pins with another processor identity: a deployment's chain changed.
    #[cfg(test)]
    pub(crate) fn with_processors(&self, processors: ContentHash) -> Self {
        Self {
            processors,
            ..self.clone()
        }
    }

    #[must_use]
    pub const fn artifact(&self) -> &ContentHash {
        &self.artifact
    }

    #[must_use]
    pub const fn snapshot(&self) -> &ContentHash {
        &self.snapshot
    }

    #[must_use]
    pub const fn processors(&self) -> &ContentHash {
        &self.processors
    }

    #[must_use]
    pub const fn configuration(&self) -> &ContentHash {
        &self.configuration
    }

    /// Refuses a changed pin rather than answering against a different loaded graph or pipeline.
    pub fn still_current(&self, current: &Self) -> StepCommitResult<()> {
        for (pinned, current, subject) in [
            (&self.artifact, &current.artifact, "graph artifact"),
            (&self.snapshot, &current.snapshot, "graph snapshot"),
            (&self.processors, &current.processors, "processor"),
            (&self.configuration, &current.configuration, "configuration"),
        ] {
            if pinned != current {
                return Err(StepCommitRefusal::PinnedVersionChanged { subject });
            }
        }
        Ok(())
    }
}

/// The catalog's version branch; graph pins contain no text preprocessing or context window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelVersions {
    Text(PinnedVersions),
    Graph(GraphPinnedVersions),
}

impl ModelVersions {
    pub fn text(&self) -> ServingResult<&PinnedVersions> {
        match self {
            Self::Text(versions) => Ok(versions),
            Self::Graph(_) => Err(ServingRefusal::TextModelRequired),
        }
    }

    pub fn graph(&self) -> ServingResult<&GraphPinnedVersions> {
        match self {
            Self::Graph(versions) => Ok(versions),
            Self::Text(_) => Err(ServingRefusal::GraphModelRequired),
        }
    }
}

/// What resolving a model name gave.
///
/// The owner is here because chapter 33 requires ownership to be checked at **every** resolution of
/// a `ModelId`, and a check that compared the context's tenant with itself would pass for every
/// input. The catalogue says who owns the model; the context says whether this request may use it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModel {
    pub owner: TenantId,
    pub versions: ModelVersions,
    /// Adapter sets this request named, with the tenant that owns each.
    pub adapters: Vec<(String, TenantId)>,
    /// Tools this request named, with the tenant that owns each.
    pub tools: Vec<(String, TenantId)>,
}

impl ResolvedModel {
    /// The resources chapter 38.1 step 2 validates, in the form `tenta-request-runtime` takes them.
    #[must_use]
    pub fn requested_resources(&self) -> RequestedResources {
        let mut resources = RequestedResources::of_model(self.owner);
        for (name, owner) in &self.adapters {
            resources = resources.with_adapter(name, *owner);
        }
        for (name, owner) in &self.tools {
            resources = resources.with_tool(name, *owner);
        }
        resources
    }
}

/// Step 3 of chapter 38.1: what a model name resolves to, and who owns it.
pub trait ModelCatalog {
    /// Resolves a model name, refusing one this deployment does not serve.
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel>;
}

/// Everything steps 8 and 9 decided, handed to whoever opens the flow.
///
/// The durability class is in here because `ARCH-STEP-COMMIT` pins it at admission and nowhere
/// else; the reservations are amounts rather than grants because granting them is the scheduler's,
/// and this crate is not the scheduler.
#[derive(Clone, Debug)]
pub struct FlowPlan {
    pub accepted: AcceptedRequest,
    /// The one authorization state machine of this request's `SecurityContextId`, owned by the
    /// serving entry and handed here as a second handle.
    ///
    /// It is on the plan rather than built by whoever implements [`FlowRuntime`] because building
    /// one here compiles perfectly and is the defect: two concurrent requests of one context would
    /// get two machines, two admission orders and two revocation orders, and a revocation taken in
    /// one would not linearise against an admission taken in the other. `CLAUDE.md` allows exactly
    /// one machine per `SecurityContextId`, and [`crate::auth::ContextAuthorities`] is where that
    /// one lives.
    pub authority: Arc<AuthorizationStateMachine>,
    /// How long, in seconds from admission, this request's operations stay authorised.
    ///
    /// Step 8's decision, taken from the tenant policy's [`crate::quota::TenantQuota`] and carried
    /// on the [`crate::quota::AdmissionHold`] the governor granted. There is no default: a tenant
    /// with no policy record is refused before this field would be read, and a zero horizon is
    /// refused when the policy is written.
    pub authorization_horizon_seconds: u64,
    pub durability: StepDurabilityClass,
    /// The request slot step 9 granted this request, and the sequence its steps run on.
    ///
    /// On the plan rather than chosen by whoever implements [`FlowRuntime`] because the slot is a
    /// **decision**, and it is the decision that makes two requests two requests: a runtime free to
    /// pick its own would hand every request slot zero, which is exactly what
    /// `ExecutorFlowRuntime` did until 2026-08-26 and why nothing above it could run two at a time.
    /// [`crate::concurrent::ConcurrentServing`] fills it from the lease its `SlotRegistry` granted;
    /// [`crate::entry::ServingEntry::serve`], which serves one request at a time, fills it with
    /// slot zero, which is the value that path has always used.
    pub slot: RequestSlotId,
    /// The security context this request was admitted under.
    ///
    /// On the plan because `ADR-0009` makes it the gate on prefix reuse: a seat's residency records
    /// which context wrote it, and a request of another context reads nothing out of that seat
    /// whatever prefix it shares. A runtime that had to derive the context from the authority would
    /// be deriving a security decision from a handle it was given for another purpose.
    pub context: SecurityContextId,
    /// The tenant this request's context belongs to.
    ///
    /// Beside the context because `PrefixSharing::WithinTenant` is a real policy and asks for this
    /// half rather than that one. A runtime that had to derive it would be deriving a security
    /// decision from a handle it was given for another purpose.
    pub tenant: TenantId,
    /// **Whether the client named no `max_tokens`**, so the number admission holds for it is the
    /// serving ceiling standing in for an answer of unknown length and not the client's own bound.
    ///
    /// It no longer decides the promise (ADR-0055): a runtime with a shared key and value pool
    /// promises **every** request only what it needs now and a top-up quantum, and grows the
    /// promise as it generates ([`FlowRuntime::keep_promise`]), whether or not the client named a
    /// `max_tokens`. Promising a request its whole reach up front let a few requests fill a pool
    /// that each used a few hundred blocks of, and the next was refused.
    pub open_ended: bool,
    pub prefill_chunk_tokens: usize,
    /// **How many of the prompt's first tokens a following turn's prompt begins with**, measured by the entry
    /// against the template's own rendering of the conversation without its generation prompt
    /// (`crate::entry::stable_prefix_of`; a template may render an earlier assistant turn without what the
    /// generation prompt put after its header, so the next turn diverges a few tokens before this prompt's end).
    /// `None` where it was not measured (nothing reads it, images) or the framing writes no generation prompt (a
    /// raw road): **such a request makes no end cut**, since no follow-up is expected for it. Read only to place a
    /// prompt's last snapshot where the next turn can attach it.
    pub stable_prefix_tokens: Option<usize>,
    /// **How many of the prompt's last tokens begin the call the request demands**
    /// ([`crate::tool_calls::CallFormat::open`]), zero for a request that demands none: no prefix that ends among them is
    /// published, since no other prompt goes on there.
    pub call_opening_tokens: usize,
    pub memory_bytes: u64,
    pub device_budget_units: u64,
    pub state_block_bytes: u64,
}

/// **A growing seat the pool cannot cover**: how many more tokens it may generate on what it has
/// promised, and the pool's own figures for the named reason.
///
/// See [`FlowRuntime::keep_promise`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityShort {
    /// Tokens the seat can still generate inside what it holds and has been promised, with the
    /// margin a speculative verify writes past its next token left out.
    pub tokens_left: usize,
    /// Blocks the top-up wanted and blocks the pool could give it.
    pub wanted_blocks: usize,
    pub room_blocks: usize,
    /// Whether the request would outgrow the whole pool on its own, so swapping other requests out
    /// could not cover it (ADR-0055): the driver then ends it without swapping anything.
    pub never_fits: bool,
    /// Whether what the seat has promised still covers the margin a pass writes past its next
    /// token, so nothing has to stop yet: the driver may swap a request out now (at a round
    /// boundary) and otherwise asks again at the next one.
    pub within_margin: bool,
    /// **Another model of the device offers an idle context, and this shortfall was said to the device's room**
    /// (the coordinator's ruling of 2026-11-20, "asked first"): while the seat is also within its margin the
    /// driver swaps nobody out and waits a boundary for that model's give, which costs the seat nothing. `false`
    /// for a model alone on its device and where nothing idle is offered: the swap is made as before.
    pub idle_offered: bool,
    /// **Another model of the device gave room for this shortfall and it is still on its way** (the idle-before-live
    /// order, the coordinator's conditions of 2026-11-21: a give named for this model's want, within
    /// `ROOM_MOVE_PATIENCE`): once the margin is gone the driver holds the seat at the boundary for it instead of
    /// swapping a live request out. `false` wherever no model gave for the want: the swap is made at once, as before.
    pub give_on_its_way: bool,
}

impl std::fmt::Display for CapacityShort {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // **No figures: a swapped-out request that could not come back** (ADR-0055).
        if self.wanted_blocks == 0 && self.room_blocks == 0 {
            return formatter.write_str(
                "kv pool exhausted: this request was swapped out to host memory and the pool could \
                 not take it back with nothing else in flight to free a block",
            );
        }
        write!(
            formatter,
            "kv pool exhausted: this request needed {} more blocks and the pool had {} free after \
             every idle seat and cached prefix was taken back and no request could be swapped out",
            self.wanted_blocks, self.room_blocks
        )
    }
}

/// **What bringing a swapped-out seat back answered** ([`FlowRuntime::swap_in`], ADR-0055).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapIn {
    /// The seat holds again exactly what it held when it was swapped out, and its promise stands.
    Restored,
    /// The pool cannot promise it its blocks now and lacks so many of them, `None` where it could never hold them beside what
    /// it holds, or where the backend lacks room of another kind for the copy (a state record, a ring); nothing moved, and it is
    /// asked again later.
    NoRoom(Option<usize>),
    /// A step or a transfer of the device stands in the way of the copy, whatever room there is; nothing moved, and it is asked
    /// again later, for a bounded time once nobody else is seated.
    Waits,
    /// The saved copy is gone (or was never there): the request cannot continue on the device and
    /// ends by the capacity stop.
    Lost,
}

/// **The pool a seat could not be taken from** (ABI 41 group 38, `SeatAcquireRepr::exhausted`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExhaustedSeatPool {
    /// Every seat id of the workspace's range is taken.
    SeatIds,
    /// The key and value block pool.
    Blocks,
    /// The recurrent-state page pool.
    StatePages,
    /// The drafter ring pool. A plugin runs such a seat undrafted instead of answering this, so
    /// the host meets it only from a plugin that did not.
    DrafterRing,
    /// The per-sequence metadata.
    Metadata,
}

impl ExhaustedSeatPool {
    /// The pool of an `exhausted` code, or `None` for 0 (a seat was taken) and an unknown code.
    #[must_use]
    pub const fn of_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::SeatIds),
            2 => Some(Self::Blocks),
            3 => Some(Self::StatePages),
            4 => Some(Self::DrafterRing),
            5 => Some(Self::Metadata),
            _ => None,
        }
    }

    /// The word a refusal and a stats row name the pool by.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SeatIds => "seat-ids",
            Self::Blocks => "blocks",
            Self::StatePages => "state-pages",
            Self::DrafterRing => "drafter-ring",
            Self::Metadata => "seat-metadata",
        }
    }
}

/// What a backend that hands seats out on demand can still give (ABI 41 `get_seat_supply`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatSupply {
    /// The seats an acquire could take now.
    pub free_seats: u64,
    /// The seat ids run `0..id_bound`.
    pub id_bound: u64,
    /// The bytes one seat costs at acquire.
    pub seat_acquire_bytes: u64,
}

/// **What a prompt chunk does about the card's room** ([`FlowRuntime::prompt_chunk_room`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkRoom {
    /// The chunk runs, the slice goes on.
    Go,
    /// The chunk runs and the slice ends after it: the want for the chunk after it was just said, and the device's other
    /// models give at their own boundaries.
    EndSlice,
    /// The chunk waits at the boundary for another model's give named for its want.
    Hold,
}

/// **What a seat waiting after a `BUSY` that moved nothing may hope for** ([`FlowRuntime::room_for_a_busy_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusyRoom {
    /// The refusal was not for want of room (its reason record names no memory): only the drain's hard bound ends the
    /// wait.
    NotForRoom,
    /// Room is on its way: a move, a spill or an import, or something of this model given just now.
    MayCome,
    /// **Only another model of the device could free a block**: it has a request in flight or an idle context to give, and
    /// nothing says it will. The wait has a longer patience than [`Self::Nothing`]'s, begun again whenever that model gets
    /// on ([`FlowRuntime::others_progress`]).
    Offered,
    /// Nothing this host knows of on the device can free a block.
    Nothing,
}

/// Steps 7 to 25 of chapter 38.1: the request flow, over a store and a backend.
///
/// The entry does not build a `FlowSetup` field by field. It hands the port everything admission
/// decided and takes back an opened flow, so a field added to `FlowSetup` by the card that owns it
/// changes the composition root and not the entry — and, more importantly, so the entry cannot
/// quietly choose a store, a backend or an output-transform program of its own.
pub trait FlowRuntime {
    /// `Send`: an ended request's store is freed on a thread of its own ([`crate::ended_requests`]).
    type Store: StepCommitStore + Send + 'static;
    type Backend: FlowBackend;

    /// **Whether this runtime's backend hands seats out on demand** (ABI 41 group 38
    /// `SeatLifecycle`, ADR-0067): the host then takes a seat with [`Self::acquire_seat`] when a
    /// request needs one and gives it back with [`Self::retire_seat`]. `false`, the default, is the
    /// fixed model: every seat id below the declared count was provisioned at load, and it is the
    /// only road for a backend that declares the group absent.
    fn dynamic_seats(&self) -> bool {
        false
    }

    /// **Takes a seat from the backend's pools** (group 38 `acquire_seat`): its id, or
    /// [`ServingRefusal::SeatPoolExhausted`] naming the pool that could not give, with nothing taken.
    /// Called only where [`Self::dynamic_seats`] is `true`.
    fn acquire_seat(&self) -> ServingResult<RequestSlotId> {
        Err(ServingRefusal::ExecutorRefused {
            subject: "acquiring a seat",
            reason: "this backend declares no seat lifecycle".to_owned(),
        })
    }

    /// **Gives an acquired seat and everything it held back** (group 38 `retire_seat`).
    fn retire_seat(&self, _slot: RequestSlotId) -> ServingResult<()> {
        Err(ServingRefusal::ExecutorRefused {
            subject: "retiring a seat",
            reason: "this backend declares no seat lifecycle".to_owned(),
        })
    }

    /// **Whether an idle acquired seat still holds something worth keeping** (ADR-0009's
    /// residency: a prompt prefix a later request may reuse). The host retires an idle acquired seat
    /// that holds nothing, so an idle server holds no seat. The default holds nothing.
    fn seat_holds_residency(&self, _slot: RequestSlotId) -> bool {
        false
    }

    /// **The seats this runtime's backend has handed out and not had back** (ADR-0067): a driver built
    /// over a backend that already holds seats (a command line's second pass, a driver rebuilt over the
    /// same executor) adopts them as its acquired set instead of asking for more beside them. The
    /// default holds none.
    fn held_seats(&self) -> Vec<RequestSlotId> {
        Vec::new()
    }

    /// **What the backend can still hand out** (group 38 `get_seat_supply`): advisory, never
    /// authority. `None` where the group is not declared.
    fn seat_supply(&self) -> Option<SeatSupply> {
        None
    }

    /// Opens the flow for one admitted request. Steps 7, 8 and 9 happen inside.
    fn open(&mut self, plan: FlowPlan) -> ServingResult<RequestFlow<Self::Store, Self::Backend>>;

    /// **Whether a prompt's stable prefix is read for a prefill chunk of `chunk`**
    /// ([`FlowPlan::stable_prefix_tokens`]): where the model's snapshot store stands on a grid finer than the
    /// chunk, so a prompt's last chunk is ended on it. The entry measures the figure (a second rendering of the
    /// conversation and a short encode) only where this answers true.
    fn reads_stable_prefix(&self, _chunk: usize) -> bool {
        false
    }

    /// Step 10: the prefill plan variants that were prepared. The flow chooses among them; nobody
    /// invents one.
    fn plan_variants(&self) -> Vec<PlanEpoch>;

    /// **Runs the next decode step of several seated requests in one device dispatch.**
    ///
    /// The driver gathers what each generating seat's next step *would* ask for and offers the set
    /// here before any of them takes its turn. What comes back is how many of those steps the
    /// backend prepared a row for; the turns that follow then take their own rows instead of
    /// dispatching, and any turn whose step turns out to differ from its hint dispatches as it
    /// always did.
    ///
    /// **A hint is advisory and a wrong one is safe.** The row is keyed on the exact slot, token and
    /// position, so a request that was cancelled, recovered or otherwise moved between the gather
    /// and its turn simply does not match, pays one ordinary dispatch, and answers correctly.
    ///
    /// `&self` for the same reason [`Self::reusable_prefix`] is: the driver holds the runtime
    /// immutably while it walks its seats.
    ///
    /// The default prepares nothing, which is what every runtime without a batched device step
    /// answers and what every fixture in this tree gets.
    fn prepare_batched_decode(&self, _steps: &[BatchedStep]) -> ServingResult<usize> {
        Ok(0)
    }

    /// **The positions one block of the pool holds**, zero where there is no pool or the runtime does not know: the driver
    /// reads which rows of a batch refused for room begin no block. The default knows none.
    fn pool_block_positions(&self) -> usize {
        0
    }

    /// **The device passes this runtime's decode steps have run so far** (batched, chained, verify and lone alike): the
    /// driver reads it around a decode round, and a round whose turns ran more than two passes was walked seat by seat,
    /// so its time is no round's cost (ADR-0062 amendment of 2026-12-08). The default counts nothing, and every round
    /// is measured.
    fn device_passes(&self) -> u64 {
        0
    }

    /// **Whether this runtime writes the prompt chunks of several seated requests in one call**
    /// (TF-P02-100, ADR-0058). The default does not, and every chunk runs on its own.
    fn prefills_rows(&self) -> bool {
        false
    }

    /// **Readies the vision tower seat of `slot` for a request's images** (ADR-0065 §5): called once, with at least one
    /// image, after the seat is chosen and before the request is opened. Nothing is encoded: the seated request's windows
    /// run at its turns ([`Self::encode_window`]). The room of all its rows is taken here where no other request's images
    /// hold or wait for any, and at its first window otherwise ([`Self::images_have_room`]): the tower reads one image at
    /// a time, so a request is seated whatever the tower's pool holds. The default refuses: a runtime with no tower cannot
    /// read an image, and the request is answered by name rather than served as if it had none.
    fn take_images(
        &mut self,
        _slot: RequestSlotId,
        _images: &[crate::image_input::PreparedImage],
    ) -> ServingResult<()> {
        Err(ServingRefusal::ChatTemplateLacks {
            field: "image_url".to_owned(),
            reason: "this server loaded no vision tower for the model".to_owned(),
        })
    }

    /// **Whether the images of the request seated on `slot` have their room in the tower's pool**, taken now where they
    /// waited for it: the rows of all of them or none, so no two requests each hold a part and wait for the other's.
    /// `false` while other requests' images hold the room, which comes back as their prompts are read. The default has
    /// nothing to wait for.
    ///
    /// # Errors
    /// Images that the whole pool cannot hold, or a tower that refuses.
    fn images_have_room(&self, _slot: RequestSlotId) -> ServingResult<bool> {
        Ok(true)
    }

    /// **Whether the images of the request seated on `slot` wait for room that other requests' images hold**
    /// ([`Self::images_have_room`]), as last answered: no turn of this seat writes anything before some of it comes back.
    /// Asks the tower nothing.
    fn images_wait(&self, _slot: RequestSlotId) -> bool {
        false
    }

    /// **Runs one image's window on the tower seat of `slot`** (ABI 91), the seat's images in prompt order and all of them
    /// before the prompt's first chunk: the text seat then reads the rows the tower seat holds. After about `budget_ms`
    /// milliseconds the tower may stop at a block's end; the same image offered again goes on from there. Zero runs the
    /// window whole. Answers whether the window is over: `false` where the tower stopped in it, nothing committed. The default
    /// refuses, as [`Self::take_images`] does.
    fn encode_window(
        &self,
        _slot: RequestSlotId,
        _image: &crate::image_input::PreparedImage,
        _budget_ms: u16,
    ) -> ServingResult<bool> {
        Err(ServingRefusal::ExecutorRefused {
            subject: "an image window",
            reason: "this server loaded no vision tower for the model".to_owned(),
        })
    }

    /// Gives back what [`Self::take_images`] and [`Self::encode_window`] left on the tower seat of `slot` (its cross region),
    /// a window it stopped in included.
    /// A seat holding none is untouched; the default has nothing to give back.
    fn release_images(&self, _slot: RequestSlotId) -> ServingResult<()> {
        Ok(())
    }

    /// Gives the tower seat's rows back **as soon as the text prompt has read them** (the encoder
    /// cache of vLLM frees an entry when the decoder has consumed it, not when the request ends):
    /// called each round for a seat whose prompt is fully written, and a no-op for a seat with no
    /// image or whose rows are already back. The text seat stays marked as imaged until
    /// [`Self::release_images`], because its key/value cache holds what the rows made.
    fn images_consumed(&self, _slot: RequestSlotId) -> ServingResult<()> {
        Ok(())
    }

    /// **Tells the runtime the round being gathered already verifies, as `round`'s runs**
    /// (TF-P02-124): another seat's draft made it a verify pass, so a request that declined
    /// drafting is asked again for its draft at its own rows' price, within the rows the round's
    /// verify calls still hold, until the driver says `None`. The default speculates with no such
    /// policy and ignores it.
    fn gather_beside_verify(&self, _round: Option<&[crate::execute::DraftRun]>) {}

    /// **Tells the runtime the seats of the round about to be gathered** (TF-P02-130), before any
    /// is asked for its draft, and `None` once the gather is done: the runtime may then decide the
    /// round as a whole — a plain batched step, or a verify round and each seat's draft length —
    /// from what each serves at these seats. The default decides nothing and ignores it.
    fn gate_round(&self, _seats: Option<&[RequestSlotId]>) {}

    /// **How many requests wait for the round about to be gathered** (TF-P02-104, 2026-11-14):
    /// seated and still writing their prompts, so a verify round's extra time delays each of them.
    /// Told before [`Self::gate_round`]; the default ignores it.
    fn note_prompts_waiting(&self, _waiting: usize) {}

    /// **Whether a prompt whose passes are cut for the decoders waits for the round about to be gathered** (ABI 80,
    /// [`tenta_schedule::planner::prompt_is_cut`]): told before [`Self::gate_round`]. Such a prompt runs one cut segment
    /// between two decode rounds, so its share of the card is the segment's over the segment and the round; a verify
    /// round three times a chained plain step's cost cut a 10.6K prompt's share from about 73 to 46 % beside two
    /// drafting clients (Qwen4-35B-A3B on one R9700, 2026-12-11). The runtime holds every drafting seat plain, on the
    /// chain, until it is told no such prompt waits. The default ignores it.
    fn note_cut_prompt_waits(&self, _waits: bool) {}

    /// **The seated requests that still wait for their first text** (`firsts`, from their prompts' first call on) when the round
    /// about to be gathered runs, whether one of them is still writing its prompt, and how long the clients that read have
    /// waited since their last texts (`waited`): told before [`Self::gate_round`]. Under a drafter that pays a pass a token
    /// ([`crate::execute::ModelStepExecutor::draft_pass_a_token`]) the runtime drafts nothing for those requests, for the drafter's
    /// reading of the prompt would stand between the client and its first text. The other seats draft only where every prompt
    /// is written and a verify round still ends within the decode gap. The default ignores it.
    fn note_first_texts(
        &self,
        _writing: bool,
        _firsts: &[RequestSlotId],
        _waited: std::time::Duration,
    ) {
    }

    /// **Whether the steps about to be gathered ride a prompt's call** (ADR-0062 amendment of 2026-12-05): `true` from a
    /// mixed round's gather until the next boundary's round (its riders' rows claimed), so no seat drafts there and no
    /// draft declines the call; `false` wherever a boundary's round makes no call (declined, held for room, refused, no
    /// prompt waiting), before the lone road gathers the seats again. The default ignores it.
    fn note_round_rides(&self, _rides: bool) {}

    /// **What the call after the round about to be gathered is** (ADR-0062 amendments of 2026-12-06,
    /// [`tenta_schedule::planner::NextCall`]), stated before every round the driver gathers: `Rides` where the driver
    /// mixes decode rows into prompt calls, a prompt waits and the planner composes the call (a chained step would be
    /// held for the seat's next step, and the mixed call that step should ride would be declined); `Prompt` where a
    /// prompt waits and the seats' next steps do not ride its call (a chained step runs ahead of its chunk); `Grows` where
    /// a seat's promise grows before its next step ([`Self::promise_grows_at`]); `Decode` otherwise. The default ignores
    /// it.
    fn note_next_call(&self, _next: tenta_schedule::planner::NextCall) {}

    /// **Runs the next prompt chunk of several seated requests in one call** (ADR-0058).
    ///
    /// The driver gathers what each prefilling seat's next chunk *would* be — its own pinned chunk
    /// — and offers the set here before any of them takes its chunk; what comes back is how many
    /// were run and held. Each seat's own prefill then takes its result instead of dispatching. As
    /// advisory as [`Self::prepare_batched_decode`]: a refusal holds nothing, every seat then runs
    /// its own chunk, and a chunk is bit for bit what its ordinary prefill computes either way.
    /// The default runs nothing.
    fn prepare_batched_prefill(
        &self,
        _chunks: &[crate::execute::PrefillChunk],
    ) -> ServingResult<usize> {
        Ok(0)
    }

    /// **[`Self::prepare_batched_prefill`] whose pass the backend may cut after about `cut_ms` milliseconds** (ABI 80,
    /// ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers): a decode round may then run before the
    /// same chunks are offered again, which go on with the pass where it stopped, every row bit for bit the uncut
    /// pass's. The default runs the pass whole.
    fn prepare_cut_prefill(
        &self,
        chunks: &[crate::execute::PrefillChunk],
        cut_ms: u16,
    ) -> ServingResult<crate::execute::PrefillCut> {
        let _ = cut_ms;
        self.prepare_batched_prefill(chunks)
            .map(crate::execute::PrefillCut::Held)
    }

    /// **Runs one seat's next prompt chunks in one word** (ABI 72, group 48 `PromptChunkRun`): `chunks` are one seat's
    /// consecutive pinned chunks in order ([`crate::entry::InFlightGeneration::pending_prefill_run`]); what comes back is
    /// how many were run and held, each then taken by the seat's own prefill in order. As advisory as
    /// [`Self::prepare_batched_prefill`]: zero, or a refusal, holds nothing. `after` are the seat's chunks after the
    /// run, whose side rows the executor may read ahead while the run is on the device; nothing of them runs. The
    /// default runs nothing.
    fn prepare_chunk_run(
        &self,
        _chunks: &[crate::execute::PrefillChunk],
        _after: &[crate::execute::PrefillChunk],
    ) -> ServingResult<usize> {
        Ok(0)
    }

    /// **[`Self::prepare_chunk_run`] that the backend may stop after about `cut_ms` milliseconds** (ABI 93):
    /// [`crate::execute::PrefillCut::Cut`] where it did, nothing held, and the same chunks offered again go on with the run,
    /// whatever ran for other seats in between. The default writes the run whole.
    fn prepare_cut_chunk_run(
        &self,
        chunks: &[crate::execute::PrefillChunk],
        after: &[crate::execute::PrefillChunk],
        cut_ms: u16,
    ) -> ServingResult<crate::execute::PrefillCut> {
        let _ = cut_ms;
        self.prepare_chunk_run(chunks, after)
            .map(crate::execute::PrefillCut::Held)
    }

    /// **Whether the card holds `slot`'s positions through `through`** (ABI 72): a prompt chunk run is offered only
    /// where it does, so no block of the run is staged or spilled inside the word. The default holds.
    fn chunk_run_room(&self, _slot: RequestSlotId, _through: usize) -> bool {
        true
    }

    /// **[`Self::prepare_batched_prefill`] with every ready seat's next decode step riding the same
    /// call** (TF-P02-128, ADR-0062 slice S2, option C1): each step crosses as a one-token deciding
    /// chunk after `chunks`, and its row is held for that seat's own decode step, exactly as
    /// [`Self::prepare_batched_decode`] holds a row. Answers how many chunks and steps were run
    /// and held; zero, or a refusal, holds nothing, and the driver runs today's round instead.
    /// The driver asks only where the backend is declared to answer a one-token chunk with its
    /// decode step's bits ([`crate::concurrent::MixedRounds`]). The default runs nothing.
    fn prepare_mixed_prefill(
        &self,
        _chunks: &[crate::execute::PrefillChunk],
        _steps: &[crate::execute::MixedStep],
    ) -> ServingResult<usize> {
        Ok(0)
    }

    /// **Keeps the promise of a seat that is growing ahead of its next step.**
    ///
    /// A runtime that promises a request only what it needs now (see [`FlowPlan::open_ended`]) is
    /// asked here, before each round, whether the seat whose next step writes device position
    /// `position` still has room promised, and tops the promise up (taking back cached prefixes
    /// and idle warm seats first) when it has not. `Ok(None)` means the seat is covered, whether it
    /// was already or has just been topped up. `Ok(Some(short))` means the pool cannot cover it:
    /// the driver then swaps a request out ([`Self::swap_out`]) and asks again, and only when no
    /// request can be swapped ends this one cleanly with `finish_reason` `length` and the short's
    /// reason, rather than letting a step fail half way.
    ///
    /// `&self` for the same reason [`Self::prepare_batched_decode`] is. The default covers every
    /// seat, which is what a runtime with no shared pool and every fixture answers.
    fn keep_promise(
        &self,
        _slot: RequestSlotId,
        _position: u64,
    ) -> ServingResult<Option<CapacityShort>> {
        Ok(None)
    }

    /// **Whether [`Self::keep_promise`] would ask the pool for more room at `position`**, asked a round ahead: such a
    /// reservation finds no step of the seat in flight ([`tenta_schedule::planner::NextCall::Grows`]). The default never
    /// asks, as its `keep_promise` does not.
    fn promise_grows_at(&self, _slot: RequestSlotId, _position: u64) -> bool {
        false
    }

    /// **Gives one idle context back to another model of the device at a committed safe point** where this model holds
    /// the device's oldest and another is short of room ([`crate::device_room`]). The default gives nothing.
    fn give_device_room(&self) -> ServingResult<()> {
        Ok(())
    }

    /// **Takes the least recently used warm idle seat back where the backend was short of records** (a verify or draft
    /// word refused `BUSY` with a `records-short` record, the memory contract's C2), at a committed safe point, and
    /// answers whether it took one, so the driver retires it and its records come back. The default takes nothing.
    fn give_records_back(&self) -> ServingResult<bool> {
        Ok(false)
    }

    /// **Demotes idle cached prefixes ahead of need** while the card's free room is under its low watermark (H2 of
    /// AMD's tier-move note of 2026-11-17), called only at a boundary where nothing decodes or prefills, so the export
    /// stalls nobody until moves overlap the compute. The default demotes nothing.
    fn demote_ahead(&self) -> ServingResult<()> {
        Ok(())
    }

    /// **Moves the tiers at a round boundary without waiting** (ABI 54, H1): collects the moves that finished and
    /// enqueues the demotions the card's watermark asks for. The default moves nothing.
    fn move_tiers(&self) -> ServingResult<()> {
        Ok(())
    }

    /// **Asks for room for `slot`, whose step or prompt chunk the backend refused with no effect, and answers what may
    /// come of it** ([`BusyRoom`]; the 3090's two-model cell of 2026-11-19: a lone seat's `BUSY` waited on a request in
    /// flight when none was): the want is said to the device's other models and an idle seat of this model that holds
    /// blocks is taken back. The default knows of nothing that could free a block.
    fn room_for_a_busy_step(&self, _slot: RequestSlotId) -> BusyRoom {
        BusyRoom::Nothing
    }

    /// **A seat of this driver committed a step or a chunk**, said for the device's other models ([`Self::others_progress`]).
    fn note_progress(&self) {}

    /// **How often the device's other models committed something so far**: a wait on them ([`BusyRoom::Offered`]) begins
    /// again when it moves.
    fn others_progress(&self) -> u64 {
        0
    }

    /// **The device's other models that offer room or have a request in flight**, by name and what each offers, for the line
    /// of a request that waited for them and got none. Empty where there is none.
    fn others_offering(&self) -> String {
        String::new()
    }

    /// **Whether a seated request still has prompt to write** (the driver's word before [`Self::move_tiers`]): the
    /// demotions nothing waits for start none while one has (the watermark's for as long as it has, an idle timer's for a
    /// bound past its due time), since their copies run on the card beside its prompt passes (AMD's 155K turn of 2026-11-19: a 4.45 GB background demotion started
    /// during a 155K prefill moved at 0.13-0.25 GB/s for 20 s, against 6 GB/s after it). Nothing by default.
    fn note_prompts_writing(&self, _writing: bool) {}

    /// **What the decode gap leaves beside a round** (the driver's word before [`Self::move_tiers`]): the time the serve loop
    /// may take at this boundary with no running client's wait past its gap, `None` where nobody waits to decode or the
    /// backend states no gap. The copies made ahead of need for prompts nobody came back for stay within it. Nothing by
    /// default.
    fn note_gap_left(&self, _left: Option<std::time::Duration>) {}

    /// **Moves the imports coming back in windows on at any turn** (ABI 60, AMD's 226K disk restore of 2026-11-18):
    /// collects the moves that finished and moves every open chain on, so a chain is not held to the round boundaries of
    /// the other clients. The default moves nothing.
    fn move_imports(&self) -> ServingResult<()> {
        Ok(())
    }

    /// **Whether a tier move holds `slot`** (ABI 54, H3): an import in flight into it. The driver seats nothing there
    /// and retires nothing there until it lands.
    fn seat_moving(&self, _slot: RequestSlotId) -> bool {
        false
    }

    /// **The clock a prefill slice is timed by**, where the device keeps one of its own (a test fixture's virtual time:
    /// what its chunks took, not what the machine running it was doing); `None` is the wall clock.
    fn slice_clock(&self) -> Option<std::time::Instant> {
        None
    }

    /// **The live seats, least recently used first** (the driver's word before a give-back: the seat whose request last
    /// emitted longest ago first), for a spill another model's shortfall takes past the idle seats. Nothing by default.
    fn note_live_order(&self, _order: &[RequestSlotId]) {}

    /// **What `slot`'s next prompt chunk does about the card's room** (the idle-before-live order, road B, the
    /// coordinator's conditions of 2026-11-21): the chunk writes through `through` positions and the one after it through
    /// `ahead`. Where the device's card lacks the room for `ahead` and another model of the device offers an idle context,
    /// the shortfall is said to the device's room a chunk early and the slice ends after this chunk
    /// ([`ChunkRoom::EndSlice`]), so that model gives at its own boundary before the backend spills this model's live seat
    /// inside a step; the chunk itself waits ([`ChunkRoom::Hold`]) only where the card lacks the room for `through` AND a
    /// give named for the want is still on its way. With `say` false only the hold is answered: no want is said and no
    /// slice is ended (a call still being chosen asks so, the review of 71f5e223e, its L3). `held` is whether this seat
    /// is held for the give now: its chunk fitting is the give landing, which consumes it (another seat's chunk fitting
    /// is not). [`ChunkRoom::Go`] by default: as before.
    fn prompt_chunk_room(
        &self,
        _slot: RequestSlotId,
        _through: usize,
        _ahead: usize,
        (_say, _held): (bool, bool),
    ) -> ChunkRoom {
        ChunkRoom::Go
    }

    /// **The positions of an import in flight for this prompt** (ABI 54, H3), `None` for none: an import enqueued for a
    /// request of `context` whose tokens begin `tokens`, into the seat a move holds. The request waits for it rather than
    /// being seated elsewhere (AMD's combined cell of 2026-11-17: re-asked while its own import was in flight, it found its
    /// seat held and no other, and was refused `429`).
    fn import_pending_for(
        &self,
        _context: tenta_core_types::SecurityContextId,
        _tokens: &[u32],
    ) -> Option<usize> {
        None
    }

    /// **Swaps the seat `slot` out to host memory at a committed safe point** (ADR-0055): what its
    /// region holds — the first `positions` positions, and the recurrent state where its model
    /// folds one — is copied out, and its blocks and promise go back to the pool. The flow on it is
    /// not touched; [`Self::swap_in`] brings the seat back exactly as it was.
    ///
    /// `Ok(false)` is a swap this runtime cannot make (no store, no room in it, a backend that
    /// keeps no copy, a prompt whose pictures the tower still holds), with no effect. A store without room gives back what idle seats left in it only where `gives` says so.
    /// `&self` for the reason [`Self::keep_promise`] is. The default swaps nothing.
    fn swap_out(&self, _slot: RequestSlotId, _positions: u64, _gives: bool) -> ServingResult<bool> {
        Ok(false)
    }

    /// **The blocks that nobody has once the seat `slot` is out** ([`Self::swap_out`]): those it holds and those it was
    /// promised, without those of its first `shared` positions, which other seats hold too where the pool holds them once. The
    /// default gives none.
    fn blocks_given(&self, _slot: RequestSlotId, _shared: usize) -> usize {
        0
    }

    /// **Whether the store holds the copies of `answers` more answers** beside what is in it, by the device's own figure; `None`
    /// where the device states none (a model whose state folds is parked where it stands, which no figure of a window prices).
    fn store_holds(&self, _answers: usize) -> Option<bool> {
        None
    }

    /// **Whether a step runs ahead of what the requests know** (a chained round or a plain one under a ticket): a copy of any seat
    /// would wait for it, and may throw it away.
    fn runs_ahead(&self) -> bool {
        false
    }

    /// **The turns of this device's models share one time**: another model's copies ended so lately that none is due `now`.
    fn turns_rest(&self, _now: std::time::Instant) -> bool {
        false
    }

    /// This model took a turn, and no model of the device takes another before `until`.
    fn note_turn(&self, _until: std::time::Instant) {}

    /// **Brings a swapped-out seat back**, promising it its blocks first: with room for
    /// `headroom_seats` more top-ups beside it, so a seat brought back is not the first one
    /// swapped out again. The default has nothing swapped, so nothing comes back.
    fn swap_in(&self, _slot: RequestSlotId, _headroom_seats: usize) -> ServingResult<SwapIn> {
        Ok(SwapIn::Lost)
    }

    /// **[`Self::prepare_batched_decode`] for a round in which some seat drafts** (TF-P02-021
    /// phase 2): every seat's run — its next token, then its draft, if any — verified in one pass,
    /// each row the single step's own. As advisory as the decode hint; the default prepares
    /// nothing.
    fn prepare_verify_batch(&self, _runs: &[crate::execute::DraftRun]) -> ServingResult<usize> {
        Ok(0)
    }

    /// **Whether the round last offered to [`Self::prepare_verify_batch`] steps plain**: its verify was refused for
    /// want of records and its seats' drafts were dropped, so the driver forms the plain batch for it.
    fn round_steps_plain(&self) -> bool {
        false
    }

    /// What the backend reports for the doorbell-to-completion interval of the step it just ran.
    ///
    /// `None` is the honest answer from a backend with no such instrument, and it makes the host
    /// overhead unavailable rather than making the whole inter-token interval look like overhead.
    /// The identifier of this instrument is [`crate::measure::DEVICE_OCCUPANCY_POINT`].
    fn last_device_occupancy(&self) -> Option<Duration>;

    /// The hardware the backend under this runtime executed the request's steps on, as that
    /// backend attested it.
    ///
    /// **This is what the production measured path means, and until 2026-08-25 it was a promise the
    /// caller kept rather than a fact the type carried.** `ARCHITECTURE.md` chapter 37 forbids a
    /// benchmark entrance that bypasses the stack production traffic takes.
    /// `MeasuredPath::ProductionServing` first meant no more than "the entry was called", so a run
    /// over this crate's own fixture ports obtained the label; that was closed by requiring a
    /// device here. The critic panel then walked round the repair in one move: this was a **default
    /// method of a public trait returning `Option<PhysicalDeviceId>`**, so a newtype around
    /// [`crate::fixture::FixtureRuntime`] that delegated every method doing work and overrode only
    /// this one produced a fully admitted `GateResult` — `path=production-serving`,
    /// `138.8371 tokens/s` — over `StubBackend`, on a seat with no device, without changing a line
    /// of shipped code. The defect had moved one method down: the caller no longer chose the label,
    /// it chose whether the device was attested.
    ///
    /// [`DeviceAttestation`] is what the answer costs now. It has no `Clone`, the newtype above no
    /// longer compiles, and the one mint in the tree reads the identity off an open device rather
    /// than taking it as an argument.
    ///
    /// **Withdrawn 2026-09-08: it does not have "no public constructor", and the macro is not "its
    /// one door".** `DeviceAttestation::__attested_by_backend_crate` is `pub` and takes the crate
    /// name as an argument, as `core-types/src/attestation.rs` says beside it; the const-assert
    /// covers the macro only. The real guard is `tenta-telemetry`'s workspace source sweep, and a
    /// sweep is a convention rather than a closure — which is why a critic reached a genuine
    /// attestation from `runtime/tools/tenta` and reduced it to `path=production-serving`.
    ///
    /// The default is `None`, and it is fail-closed rather than convenient: a runtime that does not
    /// answer has attested nothing, and a cell taken through it reduces as a diagnostic harness.
    ///
    /// **What this does not promise, said plainly.** An attestation proves that a backend crate
    /// read a live device identity on this host, not that the device executed these particular
    /// steps; the KFD offers no signature that could. What is closed is that a run with no hardware
    /// under it can carry the production label at all.
    fn attested_device(&self) -> Option<DeviceAttestation> {
        None
    }

    /// How many of `tokens` this seat's device region already holds, under `ADR-0009`.
    ///
    /// **The default is zero and it is the whole of fail-closed here.** A runtime that keeps no
    /// residency record cannot know what its seats hold, and answering anything but zero would be a
    /// serving core telling a flow to skip work no device did. Every fixture runtime in this tree
    /// takes the default, which is why a fixture run prefills exactly what it always prefilled.
    ///
    /// It is `&self` because the seat pool asks this **before** it seats — the answer is what
    /// chooses which seat a request takes — and a driver holding the runtime immutably at that
    /// moment could not offer a `&mut`.
    fn reusable_prefix(
        &self,
        _slot: RequestSlotId,
        _tenant: TenantId,
        _context: SecurityContextId,
        _tokens: &[u32],
        _chunk_tokens: usize,
    ) -> usize {
        0
    }

    /// Records what a seat's region holds after a request finished cleanly on it.
    ///
    /// Called by [`crate::concurrent::ConcurrentServing`] once the answer is in hand, and **only**
    /// then: `ADR-0009` point 2 makes a residency a claim about a completed run, and a flow that
    /// stopped part-way leaves the region in a state nothing can describe. The default does
    /// nothing, which is the honest behaviour of a runtime that keeps no such record.
    fn note_seat_residency(
        &self,
        _slot: RequestSlotId,
        _tenant: TenantId,
        _context: SecurityContextId,
        _tokens: Vec<u32>,
    ) {
    }

    /// **A request on `slot` stopped part-way, and its seat's region is nobody's now.**
    ///
    /// Called by [`crate::concurrent::ConcurrentServing`] when it abandons a seat, before the slot's
    /// lease is released. A runtime over a pooled cache gives the region's blocks back here; the
    /// default does nothing, which is the truth for a runtime that holds no device memory per seat.
    fn seat_abandoned(&self, _slot: RequestSlotId) -> ServingResult<()> {
        Ok(())
    }

    /// What the backend under this runtime declares about itself: recovery, isolation, batch
    /// mutation and — the field this method exists for — concurrency.
    ///
    /// **`None` is fail-closed and it is the default on purpose.** A runtime that does not answer
    /// has declared nothing, and [`crate::concurrent::ConcurrentServing`] refuses to seat even the
    /// first request on it rather than assuming a seat count. The alternative — defaulting to one
    /// seat — would be a serving core inventing a device's capability on its behalf, which is the
    /// same defect [`Self::attested_device`] was rewritten to close: the caller no longer chooses
    /// the label, the backend does.
    ///
    /// It is a clone rather than a borrow because the natural implementation reads it through a
    /// `RefCell` and cannot lend out what it borrowed.
    fn declarations(&self) -> Option<crate::execute::BackendDeclarations> {
        None
    }
}

/// The override the critic panel wrote against [`FlowRuntime::attested_device`] does not compile,
/// and this is the compiler refusing it.
///
/// ```compile_fail
/// use tenta_serving::{DeviceAttestation, PhysicalDeviceId};
///
/// fn attest_a_card_this_process_never_opened() -> Option<DeviceAttestation> {
///     let card = PhysicalDeviceId::new(1).expect("a card identity");
///     Some(tenta_core_types::attest_executing_device!(card))
/// }
/// ```
///
/// The macro is the only door to the type, and its expansion const-asserts the calling crate's
/// name. `tenta-serving` is not a `tenta-backend-*` crate, so the assertion fails while the
/// constant is being evaluated — a compilation error, not a run-time panic, and not something a
/// `#[cfg]`, a feature or a wrapper around the fixture can move. The runtime half of the same
/// statement is `a_runtime_the_caller_wrote_cannot_attest_a_device`, which keeps the panel's
/// newtype in the tree and shows it reducing as `diagnostic-harness`.
///
/// The same expansion inside `tenta-backend-amd` compiles, and `attest::tests::this_backend_may_
/// attest_a_card` is that positive control: the difference between the two is only which crate the
/// line is written in.
pub mod the_attestation_is_not_writable_outside_a_backend {}

/// The encoder flow of chapter 38.2, step 8: a forward pass with no autoregressive state.
///
/// It returns the activations and nothing else. There is no method here that takes or returns a
/// `LogicalStateHandle`, a `StateVersion` or a commit, which is the structural half of
/// `encoder_flow_has_no_kv_budget`: the encoder path has no way to publish state because the
/// contract it runs against has no way to say one.
pub trait EncoderModel {
    /// Runs the encoder over one input's tokens and pools the result.
    fn encode_and_pool(&mut self, tokens: &[u32]) -> ServingResult<Vec<f32>>;

    /// **Scores one already-rendered (query, document) input as a cross-encoder** (TF-P02-079):
    /// one number, the relevance of the document to the query the deployment's template put in
    /// front of it.
    ///
    /// The default refuses. An encoder that pools does not score pairs, and a reranking request
    /// against one is answered by the cosine of pooled vectors instead — which is a different
    /// question, so the two are never confused for each other.
    fn score(&mut self, _tokens: &[u32]) -> ServingResult<f32> {
        Err(ServingRefusal::PortNotInstalled {
            port: "cross-encoder scoring",
        })
    }

    /// **The logit ids [`Self::score`] reads**, in the order it reads them (a Qwen3-style
    /// cross-encoder answers `[yes, no]`). The result-cache key carries them, because two
    /// deployments of one model that score from different ids give different answers for the same
    /// tokens. Empty for an encoder that does not score, and for one whose score selects nothing.
    fn score_selection(&self) -> Vec<u32> {
        Vec::new()
    }

    /// **Scores a listwise prompt** (jina-reranker-v3, TF-P02-079 slice 4): `prompt` holds every
    /// document and the query, `markers` the position of each document's marker token and then the
    /// query's; the answer is one score per document, in order.
    ///
    /// The default refuses: only a deployment declared listwise has the projector it reads.
    fn score_listwise(&mut self, _prompt: &[u32], _markers: &[usize]) -> ServingResult<Vec<f32>> {
        Err(ServingRefusal::PortNotInstalled {
            port: "listwise reranking",
        })
    }

    /// **Every input's pooled vector, in order** — what [`Self::encode_and_pool`] answers for
    /// each. An encoder that can run several inputs in one forward pass overrides this (varlen,
    /// TF-P02-079 step 5); the default runs them one at a time, which is the same answer.
    fn encode_and_pool_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<Vec<f32>>> {
        inputs
            .iter()
            .map(|tokens| self.encode_and_pool(tokens))
            .collect()
    }

    /// **Every rendered pair's score, in order** — what [`Self::score`] answers for each, under
    /// [`Self::encode_and_pool_many`]'s rule.
    fn score_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<f32>> {
        inputs.iter().map(|tokens| self.score(tokens)).collect()
    }

    /// The versions this encoder is serving right now. Step 3's pin is compared against them.
    ///
    /// # Errors
    /// A port that serves no encoder model at all ([`GraphOnly`], S4d E6) refuses rather than
    /// minting versions for a model it does not hold.
    fn current_versions(&self) -> ServingResult<PinnedVersions>;
}

/// **The workspace seats of one loaded graph** (ADR-0047 §3, S4c2c D5): which `run_graph` slots
/// are leased. Allocated once with the graph; leasing and returning a seat allocate nothing.
#[derive(Debug)]
pub struct GraphSeats {
    busy: std::sync::Mutex<Vec<bool>>,
}

impl GraphSeats {
    /// `seats` free seats.
    #[must_use]
    pub fn new(seats: u32) -> Arc<Self> {
        Arc::new(Self {
            busy: std::sync::Mutex::new(vec![false; seats as usize]),
        })
    }

    /// The lowest free seat, or `None` when every seat is leased.
    #[must_use]
    pub fn lease(self: &Arc<Self>) -> Option<GraphSeatLease> {
        let mut busy = self.busy.lock().ok()?;
        let (slot, seat) = busy.iter_mut().enumerate().find(|(_, busy)| !**busy)?;
        *seat = true;
        Some(GraphSeatLease {
            slot: u32::try_from(slot).ok()?,
            span: 1,
            seats: Arc::clone(self),
        })
    }

    /// **A free set of `width` seats for a call in flight** (ABI 67): the lowest set `k * width .. (k + 1) * width` none
    /// of whose seats is leased, or `None`. Request `i` of the call runs in seat `k * width + i`.
    #[must_use]
    pub fn lease_set(self: &Arc<Self>, width: u32) -> Option<GraphSeatLease> {
        let width = width.max(1) as usize;
        let mut busy = self.busy.lock().ok()?;
        let sets = busy.len() / width;
        let set = (0..sets).find(|set| {
            busy.get(set * width..(set + 1) * width)
                .is_some_and(|seats| seats.iter().all(|busy| !*busy))
        })?;
        for seat in busy.get_mut(set * width..(set + 1) * width)? {
            *seat = true;
        }
        Some(GraphSeatLease {
            slot: u32::try_from(set * width).ok()?,
            span: u32::try_from(width).ok()?,
            seats: Arc::clone(self),
        })
    }

    /// How many seats are leased right now.
    #[must_use]
    pub fn leased(&self) -> usize {
        self.busy
            .lock()
            .map_or(0, |busy| busy.iter().filter(|busy| **busy).count())
    }
}

/// One leased graph workspace seat. Dropping it returns the seat, on every path.
#[derive(Debug)]
pub struct GraphSeatLease {
    slot: u32,
    /// The seats from `slot` it holds: one, or a call's set in flight ([`GraphSeats::lease_set`]).
    span: u32,
    seats: Arc<GraphSeats>,
}

impl GraphSeatLease {
    /// The `run_graph` slot this lease holds.
    #[must_use]
    pub const fn slot(&self) -> u32 {
        self.slot
    }

    /// Whether this lease was issued by `seats`.
    #[must_use]
    pub fn issued_by(&self, seats: &Arc<GraphSeats>) -> bool {
        Arc::ptr_eq(&self.seats, seats)
    }
}

impl Drop for GraphSeatLease {
    fn drop(&mut self) {
        let start = self.slot as usize;
        let end = start.saturating_add(self.span as usize);
        if let Ok(mut busy) = self.seats.busy.lock()
            && let Some(seats) = busy.get_mut(start..end)
        {
            for seat in seats {
                *seat = false;
            }
        }
    }
}

/// What one graph run produced.
#[derive(Debug)]
pub struct GraphRun {
    /// The outputs in port order, cut to the extents and bytes an `OK` answer wrote.
    pub outputs: Vec<crate::graph::HostTensor>,
    /// How many inputs had to be copied into aligned storage (zero when the frame body is
    /// 8-aligned, because every payload is 8-aligned relative to the body's start).
    pub alignment_copies: usize,
    /// The raw run, from the port admission to the settled answer; processors excluded.
    pub run_wall: Duration,
    /// The reservation that funds the outputs' bytes (ADR-0047 §4, S4d), shrunk to them after the
    /// run's staging was dropped. It travels with the outputs and is given back when the answer
    /// that owns them is dropped.
    pub funding: crate::graph_charges::TransientCharge,
    /// The graph's list the outputs' storage goes back to once the host's own output half has read it
    /// ([`crate::entry::TensorGraphAnswer::complete`]); `None` for an answer that leaves with its client ([`Self::trimmed`]).
    pub(crate) kept: Option<Arc<crate::graph::KeptOutputs>>,
}

impl GraphRun {
    /// **This run as an answer that leaves with its client** (`/v1/tensors`, whose bytes are never given back): each output's
    /// allocation trimmed to the bytes it answers where it held more, the funding shrunk to the answer's own bytes
    /// ([`crate::graph::answer_transient_bytes`]), and no list to go back to.
    #[must_use]
    pub(crate) fn trimmed(mut self) -> Self {
        for output in &mut self.outputs {
            if output.bytes.capacity() > output.bytes.len() + 8 {
                output.bytes.shrink_to_fit();
            }
        }
        self.funding
            .shrink_to(crate::graph::answer_transient_bytes(&self.outputs));
        self.kept = None;
        self
    }
}

/// **The graph port behind the entry** (ADR-0047 §3, S4c2c D1): one loaded, sealed graph over the
/// registered session's TensorGraph words. The implementation owns the session, the loaded graph
/// and the original source registration; the entry sees none of them.
pub trait GraphModel {
    /// The catalog name this graph is served under.
    fn model(&self) -> &str;

    /// The tenant that owns the loaded graph. The entry refuses a graph that is not the model the
    /// catalog resolved, by name or by owner.
    fn owner(&self) -> TenantId;

    /// The pins of the loaded graph (D2), compared before admission and again before the answer.
    fn current_versions(&self) -> &GraphPinnedVersions;

    /// Admits a frame against the loaded ports: count, dtype, rank, extents, shared symbols,
    /// payload lengths, output capacities and both bridge envelopes. No tensor or output storage
    /// is allocated before this passes.
    fn admit_inputs(&self, frame: &crate::tensor_frame::TensorFrame<'_>) -> ServingResult<()>;

    /// Leases a free workspace seat, or refuses `GraphSeatsBusy` (retryable, spends nothing).
    fn lease_seat(&mut self) -> ServingResult<GraphSeatLease>;

    /// The longest canonical request frame this graph admits under its own name, in bytes: the
    /// per-model body bound `/v1/tensors` checks `Content-Length` against before the rest of the
    /// body is received (ADR-0047 §2, S4d E4). Never above the transport bound.
    fn frame_bound(&self) -> u64;

    /// **The processor profile the load bound to this graph** by its file's SHA-256 and checked
    /// against its output ports (decision S4-17; S4d step 4), or `None`: a task route serves only
    /// a graph that has one, and `/v1/tensors` serves every graph raw.
    fn profile(&self) -> Option<&'static tenta_tensor_processors::Profile> {
        None
    }

    /// **What the profile's input stage writes for this graph** (ADR-0045 amendment of 2026-11-30, the byte input): the
    /// normalised tensor, or the canvas's bytes for a graph loaded with a byte input, whose port 0 is a port of bytes.
    fn input_element(&self) -> tenta_tensor_processors::InputElement {
        tenta_tensor_processors::InputElement::F32
    }

    /// **Whether this graph is served as the CTC recognizer whose graph ends in the device pick** (`ctc_pick_ids` and `ctc_pick_values`, its
    /// deployment's processor chain `ctc-pick-argmax/1`), the one model `/v1/vision/ocr` and `run --ocr` decode the recognition of. A
    /// recognition model that is not it is refused by the route before any request runs.
    fn ctc_pick_recognizer(&self) -> bool {
        false
    }

    /// Runs the frame on the leased seat. `body` is the reservation that funds the frame's bytes
    /// when the request owns one (a received HTTP body, S4d E4); the run grows it rather than
    /// reserving beside it. An ordinary plugin `BUSY` is `GraphBusy` and a run whose host memory
    /// does not fit the account now is `GraphMemoryBusy`, both retryable; a terminal `BUSY` or any
    /// other fault keeps its original cause.
    fn run(
        &mut self,
        seat: &GraphSeatLease,
        frame: &crate::tensor_frame::TensorFrame<'_>,
        body: Option<&crate::graph_charges::TransientCharge>,
    ) -> ServingResult<GraphRun>;

    /// **The most requests one [`Self::run_many`] call carries** (the load's `max_requests`).
    fn run_width(&self) -> usize {
        1
    }

    /// Runs the frames of several requests as one plugin call on the leased seat (G2): each
    /// answer is the one its request has alone. Every request is refused or run together; a
    /// graph that runs requests one at a time runs them in order.
    fn run_many(
        &mut self,
        seat: &GraphSeatLease,
        frames: &[crate::tensor_frame::TensorFrame<'_>],
        bodies: &[Option<&crate::graph_charges::TransientCharge>],
    ) -> ServingResult<Vec<GraphRun>> {
        frames
            .iter()
            .zip(bodies)
            .map(|(frame, body)| self.run(seat, frame, *body))
            .collect()
    }

    /// **Whether this graph keeps a call in flight** (ABI 67, group 47): its device declares the group and it holds two
    /// sets of seats, so [`Self::submit_many`] answers before the device has finished. A graph that does not runs every
    /// call to its end there.
    fn keeps_calls_in_flight(&self) -> bool {
        false
    }

    /// **Leases the seats of one call of `width` requests**: a set of `width` where calls are kept in flight
    /// ([`GraphSeats::lease_set`]), else one seat as [`Self::lease_seat`].
    fn lease_call(&mut self, width: usize) -> ServingResult<GraphSeatLease> {
        let _ = width;
        self.lease_seat()
    }

    /// **Puts one call of several requests on its way** on the seats `seat` leases: a graph that keeps calls in flight
    /// answers before the device has finished, any other runs the call ([`Self::run_many`]). Its answers are
    /// [`Self::settle`]'s, which the caller owes it before any other word of this graph but another submit on seats of
    /// its own ([`Self::lease_call`]); calls in flight together may be settled in any order.
    fn submit_many(
        &mut self,
        seat: GraphSeatLease,
        frames: &[crate::tensor_frame::TensorFrame<'_>],
        bodies: &[Option<&crate::graph_charges::TransientCharge>],
    ) -> PendingGraphRun {
        let answered = self.run_many(&seat, frames, bodies);
        PendingGraphRun::answered(answered)
    }

    /// **Whether a submitted call has finished on the device** (ABI 67), with no wait: a call answered at its submit has.
    fn finished(&mut self, pending: &PendingGraphRun) -> bool {
        let _ = pending;
        true
    }

    /// **The answers of a submitted call**, in its requests' order; the seats it held are given back.
    fn settle(&mut self, pending: PendingGraphRun) -> ServingResult<Vec<GraphRun>> {
        match pending.state {
            PendingState::Answered(answered) => answered,
            PendingState::InFlight(_) => Err(ServingRefusal::GraphRunFault {
                subject: "a call in flight on a graph that keeps none",
            }),
        }
    }
}

/// **A submitted graph call** ([`GraphModel::submit_many`]): its answers already, or a call in flight on the seats it holds,
/// owed its [`GraphModel::settle`] on the graph that submitted it.
#[derive(Debug)]
pub struct PendingGraphRun {
    pub(crate) state: PendingState,
    /// The seats the call holds until it is settled (none for a call answered at its submit).
    pub(crate) seat: Option<GraphSeatLease>,
}

/// Where a submitted call stands.
#[derive(Debug)]
pub(crate) enum PendingState {
    Answered(ServingResult<Vec<GraphRun>>),
    InFlight(crate::graph::GraphCallInFlight),
}

impl PendingGraphRun {
    /// A call answered at its submit.
    #[must_use]
    pub fn answered(answered: ServingResult<Vec<GraphRun>>) -> Self {
        Self {
            state: PendingState::Answered(answered),
            seat: None,
        }
    }

    /// Whether the call is still in flight on the device.
    #[must_use]
    pub const fn in_flight(&self) -> bool {
        matches!(self.state, PendingState::InFlight(_))
    }
}

/// **The text ports of a server that holds tensor graphs only** (S4d E1, E6): a CPU process
/// serves graph models or text and encoder models, never both, so the entry's generation runtime,
/// encoder and result cache have nothing behind them. Each refuses by naming its missing port;
/// none mints a version, a vocabulary or a device for a model it does not hold (ADR-0047 §3). A
/// text request never reaches them in practice — a graph catalog resolves no text model — and if
/// one did, it would be refused, not answered.
#[derive(Clone, Copy, Debug, Default)]
pub struct GraphOnly;

impl FlowRuntime for GraphOnly {
    type Store = tenta_request_runtime::store::InMemoryStepCommitStore;
    type Backend = crate::execute::ExecutorBackend;

    fn open(&mut self, _plan: FlowPlan) -> ServingResult<RequestFlow<Self::Store, Self::Backend>> {
        Err(ServingRefusal::PortNotInstalled {
            port: "generation runtime",
        })
    }

    fn plan_variants(&self) -> Vec<PlanEpoch> {
        Vec::new()
    }

    fn last_device_occupancy(&self) -> Option<Duration> {
        None
    }
}

impl EncoderModel for GraphOnly {
    fn encode_and_pool(&mut self, _tokens: &[u32]) -> ServingResult<Vec<f32>> {
        Err(ServingRefusal::PortNotInstalled {
            port: "encoder model",
        })
    }

    fn current_versions(&self) -> ServingResult<PinnedVersions> {
        Err(ServingRefusal::PortNotInstalled {
            port: "encoder model",
        })
    }
}

impl EmbeddingResultCache for GraphOnly {
    fn lookup(&self, _key: &ContentHash) -> Option<Vec<f32>> {
        None
    }

    fn publish(&mut self, _key: &ContentHash, _pooled: &[f32]) {}
}

/// The result cache of chapter 38.2, step 6.
///
/// Keyed by a digest built from preprocessing and embedding inputs only — see
/// [`crate::encode::ResultCacheKey`] for exactly which, and for what is deliberately absent.
pub trait EmbeddingResultCache {
    fn lookup(&self, key: &ContentHash) -> Option<Vec<f32>>;
    fn publish(&mut self, key: &ContentHash, pooled: &[f32]);
}

/// The ports one serving entry has, with a refusal for each one that is absent.
///
/// A struct of `Option`s rather than four separate arguments, so the refusal for a missing port is
/// written once and names the port. An entry built with no tokenizer is a legal object — it just
/// refuses every generation request, which is what an operator who forgot to configure one should
/// see rather than a request answered by some other means.
pub struct InstalledPorts<'ports> {
    pub verifier: Option<&'ports dyn CredentialVerifier>,
    pub template: Option<&'ports dyn ChatTemplateRenderer>,
    pub encoder: Option<&'ports dyn PromptEncoder>,
    pub catalog: Option<&'ports dyn ModelCatalog>,
}

impl<'ports> InstalledPorts<'ports> {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            verifier: None,
            template: None,
            encoder: None,
            catalog: None,
        }
    }

    pub fn verifier(&self) -> ServingResult<&'ports dyn CredentialVerifier> {
        self.verifier.ok_or(ServingRefusal::PortNotInstalled {
            port: "credential verifier",
        })
    }

    pub fn template(&self) -> ServingResult<&'ports dyn ChatTemplateRenderer> {
        self.template.ok_or(ServingRefusal::PortNotInstalled {
            port: "chat template renderer",
        })
    }

    pub fn encoder(&self) -> ServingResult<&'ports dyn PromptEncoder> {
        self.encoder.ok_or(ServingRefusal::PortNotInstalled {
            port: "prompt encoder",
        })
    }

    pub fn catalog(&self) -> ServingResult<&'ports dyn ModelCatalog> {
        self.catalog.ok_or(ServingRefusal::PortNotInstalled {
            port: "model catalogue",
        })
    }
}

impl std::fmt::Debug for InstalledPorts<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("InstalledPorts")
            .field("verifier", &self.verifier.is_some())
            .field("template", &self.template.is_some())
            .field("encoder", &self.encoder.is_some())
            .field("catalog", &self.catalog.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{GraphPinnedVersions, ModelVersions};
    use crate::error::ServingRefusal;
    use crate::fixture::{digest, versions};
    use tenta_request_runtime::StepCommitRefusal;
    use tenta_request_runtime::intake::PinnedVersions;

    /// **A graph server's text ports refuse by name and mint nothing** (S4d E1, E6): the
    /// generation runtime opens no flow, the encoder answers no vector and no versions, the cache
    /// holds nothing.
    #[test]
    fn graph_only_text_ports_refuse_by_name() {
        use super::{EmbeddingResultCache, EncoderModel, FlowRuntime, GraphOnly};
        let mut only = GraphOnly;
        assert_eq!(
            EncoderModel::current_versions(&only),
            Err(ServingRefusal::PortNotInstalled {
                port: "encoder model"
            })
        );
        assert_eq!(
            only.encode_and_pool(&[1, 2]),
            Err(ServingRefusal::PortNotInstalled {
                port: "encoder model"
            })
        );
        assert!(FlowRuntime::plan_variants(&only).is_empty());
        assert_eq!(FlowRuntime::last_device_occupancy(&only), None);
        let key = digest("graph-only-key", 1);
        only.publish(&key, &[1.0]);
        assert_eq!(only.lookup(&key), None, "nothing is held");
    }

    #[test]
    fn graph_pins_refuse_each_changed_component_without_repinning() {
        let pinned = GraphPinnedVersions {
            artifact: digest("graph-artifact", 1),
            snapshot: digest("graph-snapshot", 2),
            processors: digest("graph-processors", 3),
            configuration: digest("graph-configuration", 4),
        };
        let mut artifact = pinned.clone();
        artifact.artifact = digest("graph-artifact", 9);
        let mut snapshot = pinned.clone();
        snapshot.snapshot = digest("graph-snapshot", 9);
        let mut processors = pinned.clone();
        processors.processors = digest("graph-processors", 9);
        let mut configuration = pinned.clone();
        configuration.configuration = digest("graph-configuration", 9);
        for (changed, subject) in [
            (artifact, "graph artifact"),
            (snapshot, "graph snapshot"),
            (processors, "processor"),
            (configuration, "configuration"),
        ] {
            assert_eq!(
                pinned.still_current(&changed),
                Err(StepCommitRefusal::PinnedVersionChanged { subject })
            );
            assert_eq!(pinned.still_current(&pinned), Ok(()));
        }
        let branch = ModelVersions::Graph(pinned.clone());
        assert_eq!(branch.graph(), Ok(&pinned));
        assert_eq!(branch.text(), Err(ServingRefusal::TextModelRequired));
        assert_eq!(ServingRefusal::TextModelRequired.http_status(), 400);
    }

    #[test]
    fn the_text_branch_preserves_all_four_existing_version_checks() {
        let pinned = versions();
        let branch = ModelVersions::Text(pinned.clone());
        assert_eq!(branch.text(), Ok(&pinned));
        assert_eq!(branch.graph(), Err(ServingRefusal::GraphModelRequired));
        assert_eq!(ServingRefusal::GraphModelRequired.http_status(), 400);
        for (current, subject) in [
            (
                PinnedVersions::pin(
                    digest("changed-model", 1),
                    pinned.processors().clone(),
                    pinned.configuration().clone(),
                    pinned.context_window(),
                ),
                "model",
            ),
            (
                PinnedVersions::pin(
                    pinned.model().clone(),
                    digest("changed-processor", 2),
                    pinned.configuration().clone(),
                    pinned.context_window(),
                ),
                "processor",
            ),
            (
                PinnedVersions::pin(
                    pinned.model().clone(),
                    pinned.processors().clone(),
                    digest("changed-configuration", 3),
                    pinned.context_window(),
                ),
                "configuration",
            ),
            (
                PinnedVersions::pin(
                    pinned.model().clone(),
                    pinned.processors().clone(),
                    pinned.configuration().clone(),
                    pinned.context_window() + 1,
                ),
                "context window",
            ),
        ] {
            assert_eq!(
                branch
                    .text()
                    .expect("text versions")
                    .still_current(&current),
                Err(StepCommitRefusal::PinnedVersionChanged { subject })
            );
        }
        assert_eq!(
            branch.text().expect("text versions").still_current(&pinned),
            Ok(())
        );
    }
}
