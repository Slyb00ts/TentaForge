// =============================================================================
// File: fixture.rs
// Description: The ports, wired to deterministic implementations, so the entry's own tests exercise
//              the entry rather than a mock of it.
// Example: let mut world = World::new();
// =============================================================================

// `expect` is used here and denied everywhere else in the crate, and that is deliberate. Every
// argument below is a literal chosen to satisfy the constructor's bound, so a failure would mean
// the constructor's contract moved under the fixture — and the right answer to that is a loud stop,
// not a fallback value that would let a broken fixture pass quietly. The allowance is on this
// module and on nothing else.
#![allow(clippy::expect_used)]

//! Every port this crate declares has to have something behind it before a request can be served,
//! and the something has to be deterministic or the tests are about a random number generator.
//!
//! What is here is deliberately **not** a mock. The template renderer really renders and really
//! refuses a role it does not know; the encoder really produces a token per byte class; the flow
//! runtime really builds a `FlowSetup` and really opens a `RequestFlow`, so every commit, every
//! lease and every outbox record in a test is a real one written by `TF-P02-019`'s code. The only
//! thing standing in for hardware is `StubBackend`, which is `TF-P02-019`'s own and is honest about
//! executing nothing.

use crate::auth::{CredentialVerifier, PresentedCredential, VerifiedIdentity};
use crate::config::{
    CapabilityVerifier, ConfigKey, ConfigProvenance, HardSecurityLimits, HardwareLevel, Hierarchy,
    LevelDraft, ModelLevel, ServingConfiguration, StateLevel,
};
use crate::error::{ServingRefusal, ServingResult};
use crate::ports::ModelVersions;
use crate::ports::{
    ChatTemplateRenderer, EmbeddingResultCache, EncoderModel, FlowPlan, FlowRuntime, ModelCatalog,
    PromptEncoder, PromptText, PromptTurn, ResolvedModel,
};
use crate::quota::TenantQuota;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;
use tenta_core_types::{
    ContentHash, DeviceAttestation, PhysicalDeviceId, PlanEpoch, ProvisionedClock, RequestId,
    RevocationEpoch, SchemaId, SecureTimestamp, SecurityContextId, TenantId,
};
use tenta_request_runtime::flow::{FlowSetup, RequestFlow};
use tenta_request_runtime::intake::{
    AcceptedRequest, GenerationParameters, PinnedVersions, PromptWindowPolicy,
};
use tenta_request_runtime::reservation::{Reservation, ReservationKind};
use tenta_request_runtime::sample::{
    OutputTransformStep, SelectionInput, StepLogits, TokenSelection,
};
use tenta_request_runtime::store::InMemoryStepCommitStore;
use tenta_request_runtime::stub::{StubBackend, StubModel, StubVocabulary};
use tenta_security::{
    AuthorizationStateMachine, PolicyVersion, Scope, ScopeSet, SecurityContext, SecurityRefusal,
    SubjectId,
};

/// The tenant every fixture request belongs to.
pub const TENANT: u64 = 7;
/// The security context every fixture request is admitted under.
pub const CONTEXT: u64 = 11;
/// The secret the fixture verifier accepts, and the one string `no_secret_in_logs` searches for.
pub const SECRET: &str = "s3cr3t-bearer-material-do-not-log";
/// The model name the fixture catalogue serves.
pub const MODEL: &str = "fixture-model";
/// The second the fixture clock stands at.
pub const NOW_SECONDS: u64 = 1_000;
/// The second the fixture credential stops being one.
///
/// A **finite** expiry, a day past the fixture clock. It used to be `u64::MAX`, because
/// `tenta-request-runtime` minted every admission token with `expires_at: u64::MAX` and
/// `tenta-security` refuses a token that would outlive its credential — so a credential with a real
/// expiry could not reach a commit at all. `TF-P02-019` closed that: the flow now clamps every
/// token to the admission grant's horizon and the credential's own expiry, whichever is sooner. The
/// fixture therefore carries the ordinary case rather than the impossible one, and every commit a
/// test makes is made under a credential that really does run out.
pub const CREDENTIAL_EXPIRY_SECONDS: u64 = NOW_SECONDS + 86_400;
/// How long the fixture tenant's admission grant authorises a request's operations for.
///
/// An hour, which is shorter than [`CREDENTIAL_EXPIRY_SECONDS`] is away, so the clamp inside
/// `RequestFlow::open` picks the horizon and a reader can tell which of the two bounds is in force.
pub const AUTHORIZATION_HORIZON_SECONDS: u64 = 3_600;

/// A digest in a named domain, for a fixture version.
#[must_use]
pub fn digest(name: &str, byte: u8) -> ContentHash {
    let domain = SchemaId::new(name, 1).expect("a fixture schema identifier");
    ContentHash::new(domain, [byte; 32])
}

#[must_use]
pub fn tenant() -> TenantId {
    TenantId::new(TENANT).expect("a fixture tenant")
}

#[must_use]
pub fn context_id() -> SecurityContextId {
    SecurityContextId::new(CONTEXT).expect("a fixture context")
}

pub fn clock() -> ProvisionedClock {
    ProvisionedClock::at(SecureTimestamp::from_seconds(NOW_SECONDS))
}

/// The fixture tenant's policy record, including the authorization horizon step 8 pins.
///
/// One definition, used by the tests, both examples and the host-overhead harness, so the horizon a
/// measured request runs under is the horizon a tested request runs under.
pub fn quota() -> ServingResult<TenantQuota> {
    TenantQuota::of(16, 60, 4, 4_096, AUTHORIZATION_HORIZON_SECONDS)
}

pub fn versions() -> PinnedVersions {
    PinnedVersions::pin(
        digest("fixture-model-version", 1),
        digest("fixture-processor-version", 2),
        digest("fixture-configuration-version", 3),
        4096,
    )
}

/// A verifier that accepts exactly one secret and says nothing about why it refused another.
#[derive(Debug)]
pub struct FixtureVerifier {
    /// When the credential this verifier issues stops being one.
    ///
    /// [`CREDENTIAL_EXPIRY_SECONDS`] by default — a real, finite expiry, which the default fixture
    /// credential did not have until `TF-P02-019` round 3. Before that the flow minted every
    /// admission token with `expires_at: u64::MAX`, `tenta-security` refused a token outliving its
    /// credential, and so an expiring credential could not reach a commit; the fixture's `u64::MAX`
    /// was the shape of that defect rather than a choice. The flow now clamps each token to the
    /// admission grant's horizon and the credential's expiry, so the ordinary case is the default
    /// here and [`Self::expiring_at`] is for putting the expiry in the past.
    expires_at_seconds: u64,
    /// The `SecurityContextId` this verifier issues.
    ///
    /// Configurable so a test can put two different security contexts through one entry, which is
    /// what `two_security_contexts_do_not_share_an_authorization_machine` needs: the entry keeps one
    /// authorization state machine per context, and a fixture that could only ever produce one
    /// context could not tell a correct registry from a single shared machine.
    context: u64,
    /// The material this verifier accepts, so two contexts are reached by two different secrets.
    secret: String,
}

impl Default for FixtureVerifier {
    fn default() -> Self {
        Self {
            expires_at_seconds: CREDENTIAL_EXPIRY_SECONDS,
            context: CONTEXT,
            secret: SECRET.to_owned(),
        }
    }
}

impl FixtureVerifier {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The same verifier, issuing a credential that stops being one at `seconds`.
    #[must_use]
    pub fn expiring_at(mut self, seconds: u64) -> Self {
        self.expires_at_seconds = seconds;
        self
    }

    /// The same verifier, accepting `secret` and issuing `context` instead of the fixture's.
    ///
    /// Both at once, because a second context reached by the same secret would be a verifier that
    /// answers two ways to one input.
    #[must_use]
    pub fn issuing(mut self, secret: &str, context: u64) -> Self {
        self.secret = secret.to_owned();
        self.context = context;
        self
    }
}

impl CredentialVerifier for FixtureVerifier {
    fn verify(&self, presented: &PresentedCredential) -> Option<VerifiedIdentity> {
        if presented.material() != self.secret {
            return None;
        }
        Some(VerifiedIdentity {
            context: SecurityContextId::new(self.context).ok()?,
            tenant: TenantId::new(TENANT).ok()?,
            subject: SubjectId::new("fixture-subject").ok()?,
            scopes: ScopeSet::of(&[
                Scope::Inference,
                Scope::ModelRead,
                Scope::CacheRead,
                Scope::CacheWrite,
                Scope::AdapterRead,
            ]),
            expires_at: SecureTimestamp::from_seconds(self.expires_at_seconds),
        })
    }
}

/// A renderer that spells the conversation and refuses a role it does not know.
///
/// The role vocabulary is `tenta-templates`'; this fixture holds the three names that crate's
/// `ChatRole` holds, because a fixture that accepted every string would make
/// `unknown_variant_is_refused` pass without the entry propagating anything.
#[derive(Debug, Default)]
pub struct FixtureTemplate {
    /// Markup the template writes after the last turn, as a real template writes its assistant
    /// opener: what opens a reasoning span, when a test needs one opened by the template.
    opener: Option<&'static str>,
    /// The rendering without the generation prompt is refused, as a template that raises without it.
    refuses_plain: bool,
    /// An assistant turn standing after the last user turn is rendered with `<think>` before its content, and
    /// without it once a later user turn exists: the last-query logic of Qwen3.5 0.8B's template, in small.
    marks_after_the_last_query: bool,
    /// A user turn standing right after a tool's result is refused, as a template that raises for it.
    refuses_a_user_turn_after_a_result: bool,
}

impl FixtureTemplate {
    /// The template that writes nothing after the turns.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            opener: None,
            refuses_plain: false,
            marks_after_the_last_query: false,
            refuses_a_user_turn_after_a_result: false,
        }
    }

    /// The template that writes `opener` after the turns, as markup.
    #[must_use]
    pub const fn opening(opener: &'static str) -> Self {
        Self {
            opener: Some(opener),
            refuses_plain: false,
            marks_after_the_last_query: false,
            refuses_a_user_turn_after_a_result: false,
        }
    }

    /// The same template, refusing a conversation in which a user turn stands right after a tool's result.
    #[must_use]
    pub const fn refusing_a_user_turn_after_a_result(mut self) -> Self {
        self.refuses_a_user_turn_after_a_result = true;
        self
    }

    /// The same template, rendering an assistant turn after the last user turn with `<think>` before its content.
    #[must_use]
    pub const fn marking_turns_after_the_last_query(mut self) -> Self {
        self.marks_after_the_last_query = true;
        self
    }

    /// The same template, refusing to render the conversation without its generation prompt.
    #[must_use]
    pub const fn refusing_the_plain_rendering(mut self) -> Self {
        self.refuses_plain = true;
        self
    }
}

impl ChatTemplateRenderer for FixtureTemplate {
    fn render(&self, turns: &[PromptTurn]) -> ServingResult<PromptText> {
        const ROLES: &[&str] = &["system", "user", "assistant", "tool"];
        let mut rendered = PromptText::new();
        if self.refuses_a_user_turn_after_a_result
            && turns
                .windows(2)
                .any(|pair| matches!(pair, [result, query] if result.role == "tool" && query.role == "user"))
        {
            return Err(ServingRefusal::ChatTemplateLacks {
                field: "messages".to_owned(),
                reason: "this fixture refuses a user turn right after a tool's result".to_owned(),
            });
        }
        let last_query = turns.iter().rposition(|turn| turn.role == "user");
        for (index, turn) in turns.iter().enumerate() {
            if !turn.images.is_empty() {
                return Err(ServingRefusal::ChatTemplateLacks {
                    field: "image_url".to_owned(),
                    reason: "this chat template has no image support".to_owned(),
                });
            }
            if !ROLES.contains(&turn.role.as_str()) {
                return Err(ServingRefusal::RequestFieldUnknownVariant {
                    field: "role",
                    named: turn.role.clone(),
                    known: ROLES.iter().map(|role| (*role).to_owned()).collect(),
                });
            }
            rendered.push_markup(&turn.role);
            rendered.push_markup(":");
            if self.marks_after_the_last_query
                && turn.role == "assistant"
                && last_query.is_none_or(|query| index > query)
            {
                rendered.push_markup("<think>");
            }
            rendered.push_content(&turn.content);
            rendered.push_markup("\n");
        }
        if let Some(opener) = self.opener {
            rendered.push_markup(opener);
        }
        Ok(rendered)
    }

    fn render_without_generation_prompt(
        &self,
        turns: &[PromptTurn],
        _context: &crate::ports::RenderContext<'_>,
    ) -> ServingResult<Option<PromptText>> {
        // a template that writes nothing after the turns has no generation prompt to leave out
        if self.opener.is_none() {
            return Ok(None);
        }
        if self.refuses_plain {
            return Err(ServingRefusal::ChatTemplateLacks {
                field: "add_generation_prompt".to_owned(),
                reason: "this fixture refuses the rendering without its generation prompt"
                    .to_owned(),
            });
        }
        Self {
            opener: None,
            refuses_plain: false,
            marks_after_the_last_query: self.marks_after_the_last_query,
            refuses_a_user_turn_after_a_result: self.refuses_a_user_turn_after_a_result,
        }
        .render(turns)
        .map(Some)
    }

    /// A call in Mistral's form.
    fn call_format(&self) -> crate::tool_calls::CallFormat {
        crate::tool_calls::CallFormat::of(crate::tool_calls::CallForm::Mistral)
    }

    fn template_version(&self) -> ContentHash {
        digest("fixture-template-version", 5)
    }
}

/// An encoder that maps each byte to a token identifier deterministically.
///
/// Not a tokenizer. `TF-P02-033` owns tokenization and this crate implements none: what this does
/// is give the entry something that turns text into identifiers so the rest of the flow has an
/// input, and it is exactly as honest about that as `StubBackend` is about executing nothing.
#[derive(Debug)]
pub struct FixtureEncoder {
    vocabulary: u32,
}

impl FixtureEncoder {
    pub const fn over(vocabulary: u32) -> Self {
        Self { vocabulary }
    }
}

impl PromptEncoder for FixtureEncoder {
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err(ServingRefusal::RequestFieldMissing { field: "messages" });
        }
        Ok(prompt
            .as_str()
            .bytes()
            .map(|byte| u32::from(byte) % self.vocabulary)
            .collect())
    }

    fn tokenizer_version(&self) -> ContentHash {
        digest("fixture-tokenizer-version", 6)
    }

    // one token a byte: a token ends where its byte does
    fn tokens_ending_within(&self, tokens: &[u32], rendered: &str, bytes: usize) -> Option<usize> {
        (tokens.len() == rendered.len() && bytes <= rendered.len()).then_some(bytes)
    }
}

/// A catalogue with one model in it, owned by the fixture tenant.
#[derive(Debug)]
pub struct FixtureCatalog {
    owner: TenantId,
}

impl Default for FixtureCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl FixtureCatalog {
    #[must_use]
    pub fn new() -> Self {
        Self { owner: tenant() }
    }

    /// The same catalogue, saying the model belongs to somebody else. What an ownership refusal
    /// looks like from the entry's side.
    pub fn owned_by(tenant: u64) -> ServingResult<Self> {
        Ok(Self {
            owner: TenantId::new(tenant)
                .map_err(|error| ServingRefusal::Authorization(SecurityRefusal::Core(error)))?,
        })
    }
}

impl ModelCatalog for FixtureCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        if name != MODEL {
            return Err(ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named: name.to_owned(),
                known: vec![MODEL.to_owned()],
            });
        }
        Ok(ResolvedModel {
            owner: self.owner,
            versions: ModelVersions::Text(versions()),
            adapters: Vec::new(),
            tools: Vec::new(),
        })
    }
}

/// Step 19, as a fixture: the ordered transforms are `TF-P02-022`'s, and this stands in for them by
/// selecting the largest logit and reporting how many candidates there were.
///
/// It is written to be *visibly* a fixture rather than a sampler: there is no temperature, no
/// nucleus and no constraint here, and the entry never looks at it, because chapter 38's invariant
/// puts all three in the transform layer.
#[derive(Debug)]
pub struct FixtureTransforms {
    /// How long one decode step is made to take, so a test can see *when* something happened.
    ///
    /// Zero for every fixture that is not about timing, and the fixture's only knob that spends
    /// wall clock. It exists because the defect this crate had to reproduce — every fragment handed
    /// to the transport after the loop rather than as it was committed — is invisible on a stub
    /// backend that finishes a whole request in microseconds: with no time between two commits,
    /// "stamped as it was released" and "stamped at the end" produce the same numbers. A step that
    /// takes a known, measurable time makes the two answers differ by two orders of magnitude, so
    /// the assertion is about the shape of the run rather than about a clock's resolution.
    step_delay: Duration,
}

impl FixtureTransforms {
    /// Transforms that decide instantly. What every test that is not about timing uses.
    #[must_use]
    pub const fn instant() -> Self {
        Self {
            step_delay: Duration::ZERO,
        }
    }

    /// Transforms that spend `delay` inside step 19 of every decode step.
    #[must_use]
    pub const fn taking(delay: Duration) -> Self {
        Self { step_delay: delay }
    }
}

impl OutputTransformStep for FixtureTransforms {
    fn apply(
        &mut self,
        _input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> tenta_request_runtime::error::StepCommitResult<TokenSelection> {
        // Inside the decode step, before the commit: a step that genuinely takes time, rather than
        // a sleep the harness performs around the call, which would time something the flow never
        // did.
        if !self.step_delay.is_zero() {
            std::thread::sleep(self.step_delay);
        }
        let values = logits.values();
        let mut best = 0_u32;
        let mut best_value = f32::NEG_INFINITY;
        for (index, value) in values.iter().enumerate() {
            if *value > best_value {
                best_value = *value;
                best = u32::try_from(index).unwrap_or(0);
            }
        }
        TokenSelection::of(best, logits.vocabulary())
    }
}

/// The flow runtime: a real `RequestFlow` over `TF-P02-019`'s in-memory store and stub backend.
#[derive(Debug)]
pub struct FixtureRuntime {
    /// What the backend's vocabulary spells for each token, or `None` for `TF-P02-019`'s own.
    ///
    /// `None` rather than a copy of `StubVocabulary::fixture`'s eleven entries, because a copy is a
    /// second place holding the same table. It is a `Some` in exactly one kind of test: one that
    /// puts *marker-looking text* into ordinary pieces — `<tool_call>` and `[PAD]` spelled as
    /// content — to prove the delivered answer carries them verbatim while every framing decision
    /// upstream was taken on token identifiers.
    spelling: Option<Vec<String>>,
    script: Vec<u32>,
    /// What the backend would report for its doorbell-to-completion interval, if it had one.
    occupancy: Option<Duration>,
    /// How long each decode step of this runtime's flows takes. See [`FixtureTransforms`].
    step_delay: Duration,
    /// What the entry handed this runtime at each `open`, in the order it handed them.
    ///
    /// Recorded because both facts a test needs are about what *reaches* the flow rather than about
    /// the answer a request produces: which authorization machine, and which authorization horizon.
    /// Neither is visible in a `ServingAnswer`.
    handed: Vec<HandedFlow>,
    /// How this runtime mints the attestation it answers with, and for which card. `None` for
    /// every constructor this crate ships.
    ///
    /// **A mint rather than a stored `DeviceAttestation`, and that is the point of the shape.** An
    /// attestation is not `Clone`, so a runtime that held one could answer with it once and never
    /// again; every answer has to be minted afresh, which for a real backend means going back
    /// through the live device read. This fixture therefore holds the *function* and the card, and
    /// the function is supplied by this crate's own tests — `attesting` is `#[cfg(test)]` and is
    /// not part of the `fixture` feature, so nothing a measurement harness can build reaches it.
    /// The mint is named in `tests.rs` and nowhere else in this crate: `tests.rs` is compiled only
    /// under `#[cfg(test)]`, while this file is compiled into the `fixture` feature as well.
    attestation: Option<FixtureAttestation>,
}

/// How a `#[cfg(test)]` caller mints the attestation this fixture answers with, and for which card.
///
/// A named pair rather than two fields, so the invariant is in the type: a fixture either has both
/// halves or neither, and there is no state in which a card is set with no mint to produce it.
type FixtureAttestation = (fn(PhysicalDeviceId) -> DeviceAttestation, PhysicalDeviceId);

/// What one `FlowRuntime::open` was given, kept so a test can look at it.
#[derive(Clone, Debug)]
pub struct HandedFlow {
    /// The machine the entry handed this flow. `std::ptr::eq` on two of these is the whole
    /// statement of "one `SecurityContextId`, one authorization state machine".
    pub authority: Arc<AuthorizationStateMachine>,
    /// The horizon step 8 decided for this request, as it arrived at the flow.
    pub authorization_horizon_seconds: u64,
    /// The generation parameters the entry resolved for this request.
    pub parameters: GenerationParameters,
}

impl Default for FixtureRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl FixtureRuntime {
    /// The default script: three text pieces and then the end-of-sequence token.
    #[must_use]
    pub fn new() -> Self {
        Self {
            spelling: None,
            script: vec![0, 1, 5, 10],
            occupancy: None,
            step_delay: Duration::ZERO,
            handed: Vec::new(),
            attestation: None,
        }
    }

    /// The default runtime, attesting `device` through the `mint` its caller supplies.
    ///
    /// `#[cfg(test)]` and not part of the `fixture` feature, and the mint is a parameter rather
    /// than a call in this file. See the field's own note.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn attesting(
        mint: fn(PhysicalDeviceId) -> DeviceAttestation,
        device: PhysicalDeviceId,
    ) -> Self {
        Self {
            attestation: Some((mint, device)),
            ..Self::new()
        }
    }

    /// The same runtime over a vocabulary that spells `entries`, producing `script`.
    ///
    /// The last entry is the end-of-sequence token, as `StubVocabulary::of` defines it.
    #[must_use]
    pub fn spelling(entries: &[&str], script: Vec<u32>) -> Self {
        Self {
            spelling: Some(entries.iter().map(|entry| (*entry).to_owned()).collect()),
            script,
            occupancy: None,
            step_delay: Duration::ZERO,
            handed: Vec::new(),
            attestation: None,
        }
    }

    /// The same runtime, with every decode step taking `delay`.
    ///
    /// The one fixture that spends wall clock, and the reason it exists is in
    /// [`FixtureTransforms`]: a request whose steps are instantaneous cannot tell a stamp taken at
    /// the handover from a stamp taken at the end of the run.
    #[must_use]
    pub fn stepping_every(mut self, delay: Duration) -> Self {
        self.step_delay = delay;
        self
    }

    /// What the entry handed this runtime, oldest first.
    #[must_use]
    pub fn handed(&self) -> &[HandedFlow] {
        &self.handed
    }
}

impl FlowRuntime for FixtureRuntime {
    type Store = InMemoryStepCommitStore;
    type Backend = StubBackend;

    fn open(&mut self, plan: FlowPlan) -> ServingResult<RequestFlow<Self::Store, Self::Backend>> {
        let vocabulary = match &self.spelling {
            Some(entries) => StubVocabulary::of(entries.iter().map(String::as_str).collect()),
            None => StubVocabulary::fixture(),
        }
        .map_err(ServingRefusal::Flow)?;
        let model =
            StubModel::scripted(vocabulary, self.script.clone()).map_err(ServingRefusal::Flow)?;
        let backend = StubBackend::declared(model, versions()).map_err(ServingRefusal::Flow)?;
        // **The entry's machine, not one made here.** The comment this replaced said the seam could
        // not be crossed because `FlowSetup` took the machine by value; `TF-P02-019` opened it, and
        // the flow is now handed a second handle on the machine the entry owns for this request's
        // `SecurityContextId`. The context is already open in it — the entry opened it at step 1 —
        // so nothing is opened here, and opening it again would be a `DuplicateContext`.
        //
        // `Arc::new(AuthorizationStateMachine::new())` would compile on this line and would keep
        // the whole defect: two concurrent requests of one context would get two orders. There is
        // no `AuthorizationStateMachine::new()` anywhere in this crate for exactly that reason.
        let authority = Arc::clone(&plan.authority);
        self.handed.push(HandedFlow {
            authority: Arc::clone(&authority),
            authorization_horizon_seconds: plan.authorization_horizon_seconds,
            parameters: plan.accepted.parameters().clone(),
        });
        let setup = FlowSetup {
            // `ephemeral()` and not `new()`: the step commit store is where a flow's admission
            // tokens are spent, and one with no consumption journal refuses to open a flow at all.
            // This runtime holds only `Ephemeral` requests — `open_request` refuses every class
            // that survives process loss — so a consumption recorded here is exactly as durable as
            // the commit it authorises. See `tenta_request_runtime::consumption`.
            store: InMemoryStepCommitStore::ephemeral(),
            backend,
            transforms: Box::new(FixtureTransforms::taking(self.step_delay)),
            authority,
            clock: clock(),
            authorization_horizon_seconds: plan.authorization_horizon_seconds,
            durability: plan.durability,
            reservations: reservations(&plan),
            cache: tenta_request_runtime::intake::PrefixCache::new(),
            prefill_chunk_tokens: plan.prefill_chunk_tokens.max(1),
            prefill_end_cut: None,
            prefill_tail_cut: None,
            slots: tenta_executor::slot::SlotRegistry::new(4, 4096).map_err(|_| {
                ServingRefusal::PortNotInstalled {
                    port: "slot registry",
                }
            })?,
            slot: tenta_executor::slot::RequestSlotId::new(1),
            accepted: plan.accepted,
        };
        RequestFlow::open(setup).map_err(ServingRefusal::Flow)
    }

    fn plan_variants(&self) -> Vec<PlanEpoch> {
        vec![PlanEpoch::initial()]
    }

    fn last_device_occupancy(&self) -> Option<Duration> {
        self.occupancy
    }

    /// Nothing, for every runtime the `fixture` feature can build. See the field's own note.
    fn attested_device(&self) -> Option<DeviceAttestation> {
        self.attestation.map(|(mint, device)| mint(device))
    }
}

/// The `SecurityContext` the fixture verifier's credential produces, built directly.
///
/// The same identity, tenant, scopes and expiry [`FixtureVerifier`] issues, and the policy version
/// and epoch a first request is admitted under. It exists so a test that has to open a flow itself
/// — a concurrency test, which cannot go through `&mut ServingEntry` twice at once — opens one for
/// the same context the entry admitted rather than for a lookalike.
pub fn security_context() -> ServingResult<SecurityContext> {
    Ok(SecurityContext::issued(
        context_id(),
        tenant(),
        SubjectId::new("fixture-subject").map_err(ServingRefusal::Authorization)?,
        ScopeSet::of(&[
            Scope::Inference,
            Scope::ModelRead,
            Scope::CacheRead,
            Scope::CacheWrite,
            Scope::AdapterRead,
        ]),
        PolicyVersion::new(1),
        RevocationEpoch::new(0),
        SecureTimestamp::from_seconds(CREDENTIAL_EXPIRY_SECONDS),
    ))
}

/// The plan the entry would hand [`FixtureRuntime`], over the machine `authority` names.
///
/// Every field is what `ServingEntry::generate` puts there, including the authorization horizon the
/// tenant policy decided. The one thing the caller chooses is the machine, which is the whole point:
/// a test can hand two flows one handle and watch them share an order, or two handles and watch
/// them not.
pub fn flow_plan(
    authority: Arc<AuthorizationStateMachine>,
    request: RequestId,
    prompt: &[u32],
) -> ServingResult<FlowPlan> {
    let resolved = FixtureCatalog::new().resolve(MODEL)?;
    let accepted = AcceptedRequest::accept(
        request,
        security_context()?,
        GenerationParameters {
            max_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            stop: Vec::new(),
            stop_tokens: Vec::new(),
            seed: 0,
            max_time_seconds: None,
            response_format: tenta_request_runtime::intake::ResponseFormat::Text,
        },
        PromptWindowPolicy::Full,
        resolved.versions.text()?.clone(),
        &resolved.requested_resources(),
        prompt,
    )
    .map_err(ServingRefusal::Flow)?;
    Ok(FlowPlan {
        accepted,
        authority,
        authorization_horizon_seconds: AUTHORIZATION_HORIZON_SECONDS,
        durability: tenta_core_types::StepDurabilityClass::Ephemeral,
        slot: tenta_executor::slot::RequestSlotId::new(0),
        context: context_id(),
        tenant: tenant(),
        open_ended: false,
        prefill_chunk_tokens: 2,
        stable_prefix_tokens: None,
        call_opening_tokens: 0,
        memory_bytes: 4096,
        device_budget_units: 64,
        state_block_bytes: 1024,
    })
}

/// The five grants of step 9, from the amounts admission decided.
fn reservations(plan: &FlowPlan) -> Vec<Reservation> {
    [
        (ReservationKind::Memory, plan.memory_bytes.max(1)),
        (ReservationKind::State, plan.state_block_bytes.max(1)),
        (ReservationKind::RequestSlot, 1),
        (
            ReservationKind::DeviceBudget,
            plan.device_budget_units.max(1),
        ),
        (ReservationKind::NetworkBudget, 1),
    ]
    .into_iter()
    .filter_map(|(kind, amount)| Reservation::granted(kind, amount).ok())
    .collect()
}

/// An encoder that pools the tokens into a short deterministic vector.
#[derive(Debug)]
pub struct FixtureEncoderModel {
    /// How many times the forward pass ran. What a cache-hit test counts.
    passes: usize,
    /// How many calls of a many-input word ran: a test of a shared forward pass counts these.
    many_calls: usize,
}

impl Default for FixtureEncoderModel {
    fn default() -> Self {
        Self::new()
    }
}

impl FixtureEncoderModel {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            passes: 0,
            many_calls: 0,
        }
    }

    /// How many calls of the many-input words ([`EncoderModel::encode_and_pool_many`],
    /// [`EncoderModel::score_many`]) ran.
    #[must_use]
    pub const fn many_calls(&self) -> usize {
        self.many_calls
    }

    #[must_use]
    pub const fn passes(&self) -> usize {
        self.passes
    }
}

impl EncoderModel for FixtureEncoderModel {
    fn encode_and_pool(&mut self, tokens: &[u32]) -> ServingResult<Vec<f32>> {
        self.passes += 1;
        if tokens.is_empty() {
            return Err(ServingRefusal::RequestFieldMissing { field: "input" });
        }
        let mut pooled = vec![0.0_f32; 4];
        for (index, token) in tokens.iter().enumerate() {
            if let Some(slot) = pooled.get_mut(index % 4) {
                *slot += f32::from(u16::try_from(*token % 1000).unwrap_or(0));
            }
        }
        Ok(pooled)
    }

    fn encode_and_pool_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<Vec<f32>>> {
        self.many_calls += 1;
        inputs
            .iter()
            .map(|tokens| self.encode_and_pool(tokens))
            .collect()
    }

    fn score_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<f32>> {
        self.many_calls += 1;
        inputs.iter().map(|tokens| self.score(tokens)).collect()
    }

    /// A cross-encoder score: a number in `[0, 1)` read off the rendered pair's tokens, so a test
    /// can compute what the flow must report for a pair it rendered itself.
    fn score(&mut self, tokens: &[u32]) -> ServingResult<f32> {
        self.passes += 1;
        if tokens.is_empty() {
            return Err(ServingRefusal::RequestFieldMissing { field: "input" });
        }
        Ok(fixture_pair_score(tokens))
    }

    /// A listwise score per document: [`fixture_pair_score`] of the prompt cut after that
    /// document's marker, so a test can check which positions the flow found.
    fn score_listwise(&mut self, prompt: &[u32], markers: &[usize]) -> ServingResult<Vec<f32>> {
        self.passes += 1;
        let Some((_, documents)) = markers.split_last() else {
            return Err(ServingRefusal::RequestFieldMissing { field: "documents" });
        };
        documents
            .iter()
            .map(|marker| {
                prompt
                    .get(..=*marker)
                    .map(fixture_pair_score)
                    .ok_or(ServingRefusal::RequestFieldMissing { field: "markers" })
            })
            .collect()
    }

    fn current_versions(&self) -> ServingResult<PinnedVersions> {
        Ok(versions())
    }
}

/// What [`FixtureEncoderModel::score`] answers for a rendered pair's tokens.
#[must_use]
pub fn fixture_pair_score(tokens: &[u32]) -> f32 {
    let sum = tokens
        .iter()
        .fold(0_u64, |sum, token| sum.wrapping_add(u64::from(*token)));
    f32::from(u16::try_from(sum % 1000).unwrap_or(0)) / 1000.0
}

/// A result cache that keeps what it was given.
#[derive(Debug, Default)]
pub struct FixtureResultCache {
    entries: BTreeMap<Vec<u8>, Vec<f32>>,
}

impl FixtureResultCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl EmbeddingResultCache for FixtureResultCache {
    fn lookup(&self, key: &ContentHash) -> Option<Vec<f32>> {
        self.entries.get(key.digest().as_slice()).cloned()
    }

    fn publish(&mut self, key: &ContentHash, pooled: &[f32]) {
        self.entries.insert(key.digest().to_vec(), pooled.to_vec());
    }
}

/// The configuration every fixture request is answered under.
///
/// Each of the three hierarchies has more than one level with something to say, so
/// `override_hierarchy_order` has a real order to walk rather than a single level to read.
///
/// **Every `ConfigProvenance` below is a prop, and `ADR-0007` is why that has to be written down.**
/// `config/modality.toml` does not exist; `TF_DEVICE_TYPE` is not read; there is no autotuning
/// record at `autotune/prefill-chunk` and no crate in this tree reads one. The values are here to
/// give the hierarchy something at every level of all three chapters, which is what
/// `override_hierarchy_order` walks — they are not claims about artefacts. That is legitimate for a
/// fixture and would not be legitimate anywhere else: a shipped composition root is held to
/// `ConfigProvenance::evidence`, and `tenta`'s
/// `every_provenance_this_binary_prints_is_one_it_can_produce_the_evidence_for` is where it is
/// held to it. This function is behind `--features fixture`, is composed into no binary that
/// serves traffic, and the one place its citations reach a human is the `host-overhead` example,
/// which prints a fixture's report and says so.
pub fn configuration() -> ServingResult<ServingConfiguration> {
    configuration_with_ceiling(4)
}

/// [`configuration`] with the concrete model's `max_tokens` (which a request that names none
/// generates up to) set to `ceiling`, for a test of requests that run longer than four tokens.
pub fn configuration_with_ceiling(ceiling: u64) -> ServingResult<ServingConfiguration> {
    // the scripted answers of this fixture are its rows' peaks
    configuration_declaring(ceiling, &[(ConfigKey::TemperatureMilli, 0)])
}

/// [`configuration_with_ceiling`] of a model whose file declares `sampling`, and no other sampling.
pub fn configuration_declaring(
    ceiling: u64,
    sampling: &[(ConfigKey, u64)],
) -> ServingResult<ServingConfiguration> {
    let mut concrete = LevelDraft::at(ModelLevel::ConcreteModel);
    for (key, value) in sampling {
        concrete = concrete.set(
            *key,
            *value,
            ConfigProvenance::File {
                path: "config/fixture-model.toml".to_owned(),
            },
        );
    }
    let model = Hierarchy::of(vec![
        LevelDraft::at(ModelLevel::GlobalGenerationDefaults)
            .set(ConfigKey::MaxTokens, 16, ConfigProvenance::CompiledDefault)
            .set(
                ConfigKey::TopPMilli,
                1000,
                ConfigProvenance::CompiledDefault,
            )
            .set(ConfigKey::TopK, 0, ConfigProvenance::CompiledDefault)
            .set(
                ConfigKey::ContextWindowTokens,
                512,
                ConfigProvenance::CompiledDefault,
            )
            .seal()?,
        LevelDraft::at(ModelLevel::Modality)
            .set(
                ConfigKey::MaxTokens,
                12,
                ConfigProvenance::File {
                    path: "config/modality.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(ModelLevel::Architecture)
            .set(
                ConfigKey::MaxTokens,
                10,
                ConfigProvenance::File {
                    path: "config/architecture.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(ModelLevel::Family)
            .set(
                ConfigKey::MaxTokens,
                8,
                ConfigProvenance::File {
                    path: "config/family.toml".to_owned(),
                },
            )
            .seal()?,
        concrete
            .set(
                ConfigKey::MaxTokens,
                ceiling,
                ConfigProvenance::File {
                    path: "config/fixture-model.toml".to_owned(),
                },
            )
            .set(
                ConfigKey::ContextWindowTokens,
                4096,
                ConfigProvenance::File {
                    path: "config/fixture-model.toml".to_owned(),
                },
            )
            .seal()?,
    ]);

    let hardware = Hierarchy::of(vec![
        LevelDraft::at(HardwareLevel::GlobalRuntimeDefaults)
            .set(
                ConfigKey::PrefillChunkTokens,
                2,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::MaxConcurrentRequests,
                4,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::DeviceBudgetUnits,
                64,
                ConfigProvenance::CompiledDefault,
            )
            .seal()?,
        LevelDraft::at(HardwareLevel::DeviceType)
            .set(
                ConfigKey::PrefillChunkTokens,
                4,
                ConfigProvenance::Environment {
                    variable: "TF_DEVICE_TYPE".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(HardwareLevel::Vendor)
            .set(
                ConfigKey::PrefillChunkTokens,
                8,
                ConfigProvenance::File {
                    path: "config/vendor.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(HardwareLevel::Family)
            .set(
                ConfigKey::PrefillChunkTokens,
                16,
                ConfigProvenance::File {
                    path: "config/family-hardware.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(HardwareLevel::ConcreteDevice)
            .set(
                ConfigKey::PrefillChunkTokens,
                32,
                ConfigProvenance::File {
                    path: "config/0000-07-00-0.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(HardwareLevel::ValidatedAutotuneData)
            .set(
                ConfigKey::PrefillChunkTokens,
                64,
                ConfigProvenance::ValidatedAutotune {
                    record: "autotune/prefill-chunk".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(HardwareLevel::BoundedRuntimeAdaptation)
            .set(
                ConfigKey::PrefillChunkTokens,
                128,
                ConfigProvenance::RuntimeAdaptation {
                    trigger: "queue depth",
                },
            )
            .seal()?,
    ]);

    let state = Hierarchy::of(vec![
        LevelDraft::at(StateLevel::GlobalSafeEncodingDefaults)
            .set(
                ConfigKey::StepDurabilityOrdinal,
                0,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::StateBlockBytes,
                1024,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::MemoryReservationBytes,
                4096,
                ConfigProvenance::CompiledDefault,
            )
            .seal()?,
        LevelDraft::at(StateLevel::WorkloadClassAndComponent)
            .set(
                ConfigKey::StateBlockBytes,
                2048,
                ConfigProvenance::File {
                    path: "config/workload.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(StateLevel::BundleRequirement)
            .set(
                ConfigKey::StateBlockBytes,
                4096,
                ConfigProvenance::File {
                    path: "config/bundle.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(StateLevel::DeviceCapabilityAndMemorySpace)
            .set(
                ConfigKey::StateBlockBytes,
                8192,
                ConfigProvenance::File {
                    path: "config/memory-space.toml".to_owned(),
                },
            )
            .seal()?,
        LevelDraft::at(StateLevel::TenantPolicyAndErrorBudget)
            .set(
                ConfigKey::StateBlockBytes,
                16_384,
                ConfigProvenance::TenantPolicy { version: 3 },
            )
            .seal()?,
        LevelDraft::at(StateLevel::RequestOverrideWithinPolicy)
            .set(
                ConfigKey::StateBlockBytes,
                32_768,
                ConfigProvenance::RequestBody,
            )
            .seal()?,
        LevelDraft::at(StateLevel::BoundedAdaptationPerBlockAndAge)
            .set(
                ConfigKey::StateBlockBytes,
                65_536,
                ConfigProvenance::RuntimeAdaptation { trigger: "age" },
            )
            .seal()?,
    ]);

    // The capability verifier: what the device declares it can do. The hard limits: what we will not
    // do on any device. Both bound `MaxTokens`, so `override_cannot_break_hard_limit` can cross each
    // of them on its own; a model configured past them has them raised to its own ceiling.
    let verifier = CapabilityVerifier::new()
        .admits(ConfigKey::MaxTokens, ceiling.max(64))
        .admits(ConfigKey::ContextWindowTokens, 4096)
        .admits(ConfigKey::PrefillChunkTokens, 256);
    let limits = HardSecurityLimits::new()
        .at_most(ConfigKey::MaxTokens, ceiling.max(32))
        .at_most(ConfigKey::TemperatureMilli, 1000)
        .at_most(ConfigKey::TopPMilli, 1000)
        .at_most(ConfigKey::TopK, crate::wire::TOP_K_MOST)
        .at_most(ConfigKey::ContextWindowTokens, 8192)
        .at_most(ConfigKey::MemoryReservationBytes, 1 << 30)
        .at_most(ConfigKey::StepDurabilityOrdinal, 2);
    Ok(ServingConfiguration::new(
        model, hardware, state, verifier, limits,
    ))
}
