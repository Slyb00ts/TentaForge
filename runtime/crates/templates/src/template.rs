// =============================================================================
// File: template.rs
// Description: The versioned conversation template: part of the model configuration, covered by
//              the bundle signature, and renderable only inside the sandbox.
// Example: template.render(&coverage, &conversation, options, &sandbox)?
// =============================================================================

//! Chapter 20: *"Chat templates cover Jinja, ChatML, roles, multimodal placeholders, BOS/EOS
//! and generation prompts. They are part of the model configuration."* — **part of the model
//! configuration**, not data that arrives beside the model. That is what makes the two rules below
//! rules rather than options.
//!
//! ## The signature covers the template, and the check is first
//!
//! [`ConversationTemplate::render`] calls [`AssertedBundleCoverage::require`] as its first
//! statement, before it looks at the source. A template outside the signature is *rejected*, never
//! applied with a warning, and the ordering is visible in the function body rather than promised in
//! a comment: the source is not read until the requirement has returned.
//!
//! What is compared is the **digest**, not the name. A template that kept its name and changed a
//! character is a different template, and the signature was taken over the one it was taken over.
//!
//! ## The sandbox covers its effects
//!
//! The card puts it exactly: the signature answers for provenance, the sandbox answers for
//! consequences. A signed template can still loop for ever, so every rendering — Jinja and ChatML
//! alike — happens inside [`Sandbox::run`], and there is no other public function in this crate
//! that reads a template body.
//!
//! ## One rule about generation prompts and end-of-sequence tokens
//!
//! A generation prompt says *the assistant turn begins here*; an end-of-sequence token says *the
//! sequence is over*. Emitting both would ask the model to continue a sequence that has ended, so
//! when a generation prompt is appended the end-of-sequence token is not. The rule is stated in
//! [`crate::policy`] where both values are defined, and applied once, here.

use crate::chat::TemplateData;
use crate::chat::{
    Conversation, ModalityInput, ResolvedPlaceholder, RoleSet, resolve_placeholders,
};
use crate::error::{TemplateRefusal, TemplateResult};
use crate::jinja::Value;
use crate::policy::{BosEosPolicy, GenerationPrompt};
use crate::provenance::Provenance;
use crate::{chatml, jinja, mistral_tekken_v15, qwen4_chat};
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_processors::{AssertedBundleCoverage, Sandbox, SandboxUsage, SignedComponentRole};
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the template digest encoding.
pub const CONVERSATION_TEMPLATE_SCHEMA_VERSION: u32 = 1;
/// The longest a template name may be.
pub const MAX_TEMPLATE_NAME_BYTES: u64 = 128;
/// The longest a template source may be.
///
/// One number, in one place. A bound passed in at each call site would be a bound that two callers
/// could disagree about for the same bundle.
pub const MAX_TEMPLATE_SOURCE_BYTES: u64 = 256 * 1024;

/// Which template form a template is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum TemplateFormat {
    /// The Jinja subset of [`crate::jinja`].
    Jinja,
    /// The ChatML rendering of [`crate::chatml`]. A declared format, so it carries no body.
    ChatMl,
    /// Qwen4's chat format, [`crate::qwen4_chat`]: the release's own Python encoder (`Qwen4ChatEncoder`) in Rust, a
    /// declared format named by a release's `tokenizer.chat_format`. It carries no body, writes its own generation
    /// prompt and answers the cuts its encoder tokenizes at ([`RenderedPrompt::cuts`]).
    Qwen4Chat,
    /// A Mistral release with the v15 Tekken tokenizer and its own control tokens.
    MistralTekkenV15,
}

impl TemplateFormat {
    pub const ALL: &'static [Self] = &[
        Self::Jinja,
        Self::ChatMl,
        Self::Qwen4Chat,
        Self::MistralTekkenV15,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Jinja => "jinja",
            Self::ChatMl => "chatml",
            Self::Qwen4Chat => "qwen4-chat",
            Self::MistralTekkenV15 => "mistral-tekken-v15",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Jinja => 0,
            Self::ChatMl => 1,
            Self::Qwen4Chat => 2,
            Self::MistralTekkenV15 => 3,
        }
    }

    /// The format a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The format a spelling names, or nothing.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|format| format.as_str() == text)
    }

    /// The format a spelling names, refusing an unknown one.
    pub fn require(text: &str) -> TemplateResult<Self> {
        Self::parse(text).ok_or_else(|| TemplateRefusal::UnknownTemplateFormat {
            spelling: text.to_owned(),
        })
    }

    /// Whether this format reads a body at all.
    #[must_use]
    pub const fn carries_body(self) -> bool {
        match self {
            Self::Jinja => true,
            Self::ChatMl | Self::Qwen4Chat | Self::MistralTekkenV15 => false,
        }
    }

    /// Whether a rendering in this format writes its own generation prompt.
    ///
    /// A ChatML rendering is a format and not a program: it emits turns and stops, so it has no way
    /// to open the assistant turn and the crate appends the declared prompt for it.
    ///
    /// A Jinja template *is* a program, and `add_generation_prompt` is a name in its environment —
    /// [`ConversationTemplate::root_scope`] puts it there. Every chat template a model file
    /// declares uses it: Bielik's 209-byte template ends with
    /// `{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}`. Appending a
    /// second copy after the body would put the assistant header in the prompt twice, which is a
    /// shape no model was trained on — so the answer here is which side writes it, and only one
    /// side does.
    #[must_use]
    pub const fn writes_its_own_generation_prompt(self) -> bool {
        match self {
            Self::Jinja | Self::Qwen4Chat | Self::MistralTekkenV15 => true,
            Self::ChatMl => false,
        }
    }
}

impl fmt::Display for TemplateFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which revision of one template this is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TemplateVersion(u32);

impl TemplateVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for TemplateVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// What a request asks of one rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderOptions {
    /// Whether to append the template's generation prompt. Refused if the template declares none.
    pub add_generation_prompt: bool,
    /// The non-text inputs the conversation's placeholders refer to.
    pub modality_inputs: Vec<ModalityInput>,
    /// The functions the request declares, one map each (`{"type":"function","function":{…}}`).
    /// Empty supplies no `tools` name: the template sees it as not given.
    pub tools: Vec<TemplateData>,
    /// Extra named values for the template (`enable_thinking`, `reasoning_effort`, …). A name that
    /// is one of the template environment's own (`messages`, `bos_token`, …) is refused.
    pub variables: Vec<(String, TemplateData)>,
    /// **The date `strftime_now` writes** ([`crate::TemplateDate`]): the caller's, never a clock this crate reads.
    /// `None` leaves `strftime_now` unsupplied, so a template that asks for it first takes its branch for none.
    pub today: Option<crate::TemplateDate>,
}

impl RenderOptions {
    /// The options of a plain rendering: no generation prompt and no modality inputs.
    ///
    /// A named constructor rather than `Default`, because whether a prompt opens the assistant turn
    /// changes what the model does next.
    #[must_use]
    pub const fn plain() -> Self {
        Self {
            add_generation_prompt: false,
            modality_inputs: Vec::new(),
            tools: Vec::new(),
            variables: Vec::new(),
            today: None,
        }
    }

    /// The options of a rendering that asks the model to continue.
    #[must_use]
    pub const fn continuing() -> Self {
        Self {
            add_generation_prompt: true,
            modality_inputs: Vec::new(),
            tools: Vec::new(),
            variables: Vec::new(),
            today: None,
        }
    }

    /// The same options with the request's tool declarations supplied.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<TemplateData>) -> Self {
        self.tools = tools;
        self
    }

    /// The same options with extra template variables supplied.
    #[must_use]
    pub fn with_variables(mut self, variables: Vec<(String, TemplateData)>) -> Self {
        self.variables = variables;
        self
    }

    /// The same options with today's date supplied to `strftime_now`.
    #[must_use]
    pub const fn with_today(mut self, today: crate::TemplateDate) -> Self {
        self.today = Some(today);
        self
    }

    /// The same options with modality inputs supplied.
    #[must_use]
    pub fn with_inputs(mut self, inputs: Vec<ModalityInput>) -> Self {
        self.modality_inputs = inputs;
        self
    }
}

/// Who wrote one part of a rendered prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptOrigin {
    /// The template, the BOS/EOS policy, the generation prompt or a modality marker: the
    /// deployment's own text, whose control markers are the model's markers.
    Template,
    /// A conversation's content or a tool name: a client's text, whose marker-looking spellings
    /// are text and never markers.
    Content,
}

/// What one rendering produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedPrompt {
    /// The prompt text, exactly as the tokenizer will see it.
    pub text: String,
    /// The byte ranges of [`Self::text`] that a client wrote, in order, disjoint and on character
    /// boundaries — checked by [`ConversationTemplate::render`] before it returns. Everything
    /// outside them is [`PromptOrigin::Template`].
    pub content: Vec<std::ops::Range<usize>>,
    /// The offsets of [`Self::text`] where the format's encoder starts a new piece, increasing, each inside the text;
    /// empty for a format whose rendering is encoded in one pass (Jinja, ChatML). [`TemplateFormat::Qwen4Chat`]'s.
    pub cuts: Vec<usize>,
    /// Every placeholder, paired with the input that fills it.
    pub placeholders: Vec<ResolvedPlaceholder>,
    /// What the evaluation spent, so an operator can see how close a template ran to its budget.
    pub usage: SandboxUsage,
}

impl RenderedPrompt {
    /// The prompt as consecutive parts, each with who wrote it. Empty parts are skipped.
    ///
    /// Concatenated in order the parts are [`Self::text`]. Ranges that do not describe the text
    /// (out of order, past its end or inside a character) are
    /// [`TemplateRefusal::ContentProvenanceLost`], never a part read as the template's.
    pub fn segments(&self) -> TemplateResult<Vec<(PromptOrigin, &str)>> {
        segments_of(&self.text, &self.content)
    }
}

/// What a rendering's body answers beside its output: the placeholders, the content ranges, the cuts.
type RenderedBody = (
    Vec<ResolvedPlaceholder>,
    Vec<std::ops::Range<usize>>,
    Vec<usize>,
);

/// The parts of `text` split at the content ranges, refusing ranges that do not describe it.
fn segments_of<'a>(
    text: &'a str,
    content: &[std::ops::Range<usize>],
) -> TemplateResult<Vec<(PromptOrigin, &'a str)>> {
    let lost = |reason| TemplateRefusal::ContentProvenanceLost { reason };
    let mut parts = Vec::with_capacity(content.len().saturating_mul(2).saturating_add(1));
    let mut cursor = 0_usize;
    for range in content {
        if range.start < cursor || range.end < range.start {
            return Err(lost("the content ranges are not in order"));
        }
        let before = text
            .get(cursor..range.start)
            .ok_or_else(|| lost("a content range starts outside the text or inside a character"))?;
        let inside = text
            .get(range.clone())
            .ok_or_else(|| lost("a content range ends outside the text or inside a character"))?;
        if !before.is_empty() {
            parts.push((PromptOrigin::Template, before));
        }
        if !inside.is_empty() {
            parts.push((PromptOrigin::Content, inside));
        }
        cursor = range.end;
    }
    let rest = text
        .get(cursor..)
        .ok_or_else(|| lost("the last content range ends outside the text"))?;
    if !rest.is_empty() {
        parts.push((PromptOrigin::Template, rest));
    }
    Ok(parts)
}

/// A conversation template, as the model configuration holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationTemplate {
    name: String,
    version: TemplateVersion,
    format: TemplateFormat,
    source: String,
    bos_eos: BosEosPolicy,
    generation_prompt: Option<GenerationPrompt>,
    permitted_roles: RoleSet,
}

impl ConversationTemplate {
    /// Takes a template, bounding its source and refusing a body a format would never read.
    ///
    /// The source bound is [`MAX_TEMPLATE_SOURCE_BYTES`] and the check happens before the source is
    /// kept, so an over-long template is refused without being held.
    pub fn new(
        name: &str,
        version: TemplateVersion,
        format: TemplateFormat,
        source: &str,
        bos_eos: BosEosPolicy,
        generation_prompt: Option<GenerationPrompt>,
        permitted_roles: RoleSet,
    ) -> TemplateResult<Self> {
        if name.is_empty() || name.len() as u64 > MAX_TEMPLATE_NAME_BYTES {
            return Err(TemplateRefusal::SourceTooLong {
                bytes: name.len() as u64,
                allowed: MAX_TEMPLATE_NAME_BYTES,
            });
        }
        if source.len() as u64 > MAX_TEMPLATE_SOURCE_BYTES {
            return Err(TemplateRefusal::SourceTooLong {
                bytes: source.len() as u64,
                allowed: MAX_TEMPLATE_SOURCE_BYTES,
            });
        }
        if !format.carries_body() && !source.is_empty() {
            return Err(TemplateRefusal::FormatCarriesBody { format });
        }
        Ok(Self {
            name: name.to_owned(),
            version,
            format,
            source: source.to_owned(),
            bos_eos,
            generation_prompt,
            permitted_roles,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> TemplateVersion {
        self.version
    }

    #[must_use]
    pub const fn format(&self) -> TemplateFormat {
        self.format
    }

    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    #[must_use]
    pub const fn bos_eos(&self) -> &BosEosPolicy {
        &self.bos_eos
    }

    #[must_use]
    pub const fn generation_prompt(&self) -> Option<&GenerationPrompt> {
        self.generation_prompt.as_ref()
    }

    #[must_use]
    pub const fn permitted_roles(&self) -> &RoleSet {
        &self.permitted_roles
    }

    /// The template's content hash: every field that changes what it renders.
    ///
    /// This is what the bundle signature covers and what `KeyDependency::ChatTemplate` carries into
    /// a token-prefix cache key. A field added to the struct and not added here would be a field
    /// that could change without invalidating either, so `template_digest_covers_every_field`
    /// drives one mutation per field and fails if the digest stands still.
    pub fn digest(&self) -> TemplateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(CONVERSATION_TEMPLATE_SCHEMA_VERSION);
        writer.text(&self.name);
        writer.u32(self.version.get());
        writer.u32(self.format.code());
        writer.text(&self.source);
        writer.u32(u32::from(self.bos_eos.add_bos()));
        writer.u32(u32::from(self.bos_eos.add_eos()));
        writer.text(self.bos_eos.bos());
        writer.text(self.bos_eos.eos());
        match &self.generation_prompt {
            Some(prompt) => {
                writer.u32(1);
                writer.text(prompt.as_str());
            }
            None => writer.u32(0),
        }
        let roles: Vec<_> = self.permitted_roles.iter().collect();
        writer.list(roles.len());
        for role in roles {
            writer.u32(role.code());
        }
        let domain = SchemaId::new(
            "conversation-template",
            CONVERSATION_TEMPLATE_SCHEMA_VERSION,
        )?;
        Ok(writer.hash(domain)?)
    }

    /// Renders the conversation.
    ///
    /// The first statement is the coverage check, and the source is not read until it has returned.
    /// The whole evaluation then happens inside `sandbox.run`, which is the only place a
    /// [`tenta_processors::SandboxSession`] exists.
    pub fn render(
        &self,
        coverage: &AssertedBundleCoverage,
        conversation: &Conversation,
        options: RenderOptions,
        sandbox: &Sandbox,
    ) -> TemplateResult<RenderedPrompt> {
        // The signature check, before anything reads the template.
        coverage.require(
            SignedComponentRole::ChatTemplate,
            &self.name,
            &self.digest()?,
        )?;

        // The evaluation is one call, and every refusal inside it is a `TemplateRefusal`. The
        // closure hands it back as the outcome's *value* rather than as the sandbox's error,
        // because `Sandbox::run` is generic over the value and not over the error — flattening a
        // template refusal into a sandbox one would lose which of the two happened.
        let outcome =
            sandbox.run(|session| Ok(self.render_body(conversation, &options, session)))?;
        let (placeholders, content, cuts) = outcome.value?;
        // Checked once here, so a prompt handed out always splits: see `RenderedPrompt::segments`.
        segments_of(&outcome.output, &content)?;

        Ok(RenderedPrompt {
            text: outcome.output,
            content,
            cuts,
            placeholders,
            usage: outcome.usage,
        })
    }

    /// Everything the rendering does, inside the session.
    ///
    /// Private and taking a [`tenta_processors::SandboxSession`], so it is reachable only from
    /// inside [`Sandbox::run`].
    fn render_body(
        &self,
        conversation: &Conversation,
        options: &RenderOptions,
        session: &mut tenta_processors::SandboxSession,
    ) -> TemplateResult<RenderedBody> {
        let resolved = resolve_placeholders(conversation, &options.modality_inputs, session)?;
        let mut cuts = Vec::new();

        if self.bos_eos.add_bos() {
            session.emit(self.bos_eos.bos())?;
        }

        // The content ranges are offsets into the session's whole output, so the BOS above and the
        // generation prompt below — both the deployment's — sit outside every one of them.
        let content = match self.format {
            TemplateFormat::Jinja => {
                let scope = self.root_scope(conversation, options, session)?;
                jinja::evaluate(&self.source, &scope, session)?
            }
            TemplateFormat::ChatMl => {
                chatml::evaluate(conversation, &self.permitted_roles, session)?
            }
            TemplateFormat::MistralTekkenV15 => {
                let rendered = mistral_tekken_v15::evaluate(
                    conversation,
                    &self.permitted_roles,
                    options,
                    session,
                )?;
                cuts = rendered.cuts;
                rendered.content
            }
            TemplateFormat::Qwen4Chat => {
                let rendered =
                    qwen4_chat::evaluate(conversation, &self.permitted_roles, options, session)?;
                cuts = rendered.cuts;
                rendered.content
            }
        };

        // A generation prompt opens the turn the model continues, so it excludes the
        // end-of-sequence token. This is the one place that rule is written; `render` does not
        // check it a second time before entering the sandbox, because two places that must agree
        // about one rule is the shape this tree has been bitten by.
        //
        // **Which side writes the prompt is the format's answer, not this function's.** See
        // [`TemplateFormat::writes_its_own_generation_prompt`]: a Jinja body has already emitted
        // its own opener from the `add_generation_prompt` name in its scope, and emitting a second
        // one here was a defect this path carried until a template that really declares one was
        // wired to it. What does not change is the exclusion: whoever wrote the prompt, the
        // end-of-sequence token is not appended on top of it.
        if options.add_generation_prompt {
            if !self.format.writes_its_own_generation_prompt() {
                let prompt = self
                    .generation_prompt
                    .as_ref()
                    .ok_or(TemplateRefusal::GenerationPromptNotDeclared)?;
                session.emit(prompt.as_str())?;
            }
        } else if self.bos_eos.add_eos() {
            session.emit(self.bos_eos.eos())?;
        }
        Ok((resolved, content, cuts))
    }

    /// The Jinja render environment.
    ///
    /// The names below are the whole environment. A template naming anything else is
    /// [`TemplateRefusal::UnknownVariable`], which is why the list is short and written down.
    ///
    /// ## The declared optionals, and why each one is here
    ///
    /// [`DECLARED_OPTIONAL_NAMES`] and [`DECLARED_OPTIONAL_MESSAGE_KEYS`] are supplied as
    /// [`Value::Unset`]: names this build **knows about and cannot fill**, because the capability
    /// behind each one does not exist in this tree yet. A template may ask whether they were
    /// supplied and may take the branch for "no"; using one for anything else is
    /// [`TemplateRefusal::OptionalNotSupplied`] naming the missing capability.
    ///
    /// **This is not a general licence for undefined names.** A name outside both lists is
    /// [`TemplateRefusal::UnknownVariable`] wherever it appears, `is defined` included. The
    /// difference is who decided: these eleven were written down here, each against a capability with
    /// an owner. `decisions/ADR-0007-declared-optional-template-names.md` carries the argument for
    /// and against, and `an_undeclared_name_is_still_refused_even_under_is_defined` is the test that
    /// the general hole stayed shut.
    fn root_scope(
        &self,
        conversation: &Conversation,
        options: &RenderOptions,
        session: &mut tenta_processors::SandboxSession,
    ) -> TemplateResult<Vec<(String, Value)>> {
        let mut messages = Vec::with_capacity(conversation.messages().len());
        for message in conversation.messages() {
            session.step()?;
            self.permitted_roles.require(message.role())?;
            let content = crate::chat::message_content(message, session)?;
            // The role is this crate's vocabulary (`ChatRole::as_str`), so it is the template's
            // text; the content and a tool's name are the client's.
            let mut entries = vec![
                (
                    "role".to_owned(),
                    Value::Text(message.role().as_str().to_owned(), Provenance::none()),
                ),
                ("content".to_owned(), content),
            ];
            // a tool turn's function, under both keys a template reads it by: `tool_name`, and `name`, the OpenAI
            // tool message's field (Gemma 4's template names a response by it, where a request's `tool_call_id`
            // is resolved to it by the host)
            if let Some(name) = message.tool_name() {
                let id = message.tool_call_id.as_ref().map_or(Value::None, |s| {
                    Value::Text(s.clone(), Provenance::whole(s.len()))
                });
                entries.push(("tool_call_id".to_owned(), id));
                for key in ["tool_name", "name"] {
                    entries.push((
                        key.to_owned(),
                        Value::Text(name.to_owned(), Provenance::whole(name.len())),
                    ));
                }
            }
            for (key, reason) in DECLARED_OPTIONAL_MESSAGE_KEYS {
                if *key == "reasoning_content"
                    && let Some(text) = message.reasoning()
                {
                    let written = Value::Text(text.to_owned(), Provenance::whole(text.len()));
                    entries.push(((*key).to_owned(), written));
                    continue;
                }
                if *key == "tool_calls" && !message.tool_calls().is_empty() {
                    let calls = message
                        .tool_calls()
                        .iter()
                        .map(|call| {
                            Value::template_map(vec![
                                (
                                    "id".to_owned(),
                                    if call.id.is_empty() {
                                        Value::None
                                    } else {
                                        Value::Text(
                                            call.id.clone(),
                                            Provenance::whole(call.id.len()),
                                        )
                                    },
                                ),
                                (
                                    "type".to_owned(),
                                    Value::Text("function".to_owned(), Provenance::none()),
                                ),
                                (
                                    "function".to_owned(),
                                    Value::template_map(vec![
                                        (
                                            "name".to_owned(),
                                            Value::Text(
                                                call.name.clone(),
                                                Provenance::whole(call.name.len()),
                                            ),
                                        ),
                                        ("arguments".to_owned(), Value::of(&call.arguments)),
                                    ]),
                                ),
                            ])
                        })
                        .collect();
                    entries.push(((*key).to_owned(), Value::list(calls)));
                    continue;
                }
                entries.push(((*key).to_owned(), Value::Unset(reason)));
            }
            messages.push(Value::template_map(entries));
        }
        let mut scope = vec![
            ("messages".to_owned(), Value::list(messages)),
            (
                "bos_token".to_owned(),
                Value::Text(self.bos_eos.bos().to_owned(), Provenance::none()),
            ),
            (
                "eos_token".to_owned(),
                Value::Text(self.bos_eos.eos().to_owned(), Provenance::none()),
            ),
            (
                "add_generation_prompt".to_owned(),
                Value::Bool(options.add_generation_prompt),
            ),
            (
                "generation_prompt".to_owned(),
                Value::Text(
                    self.generation_prompt
                        .as_ref()
                        .map_or_else(String::new, |prompt| prompt.as_str().to_owned()),
                    Provenance::none(),
                ),
            ),
        ];
        // **`tools` is the request's own field, never a template variable** (ADR-0051): a
        // `chat_template_kwargs` that named it would hand the template tool declarations the
        // request did not declare, past the checks its `tools` field takes.
        if options.variables.iter().any(|(name, _)| name == "tools") {
            return Err(TemplateRefusal::UnknownVariable {
                path: "tools (a template variable cannot replace the request's own tools)"
                    .to_owned(),
            });
        }
        // **`strftime_now` is the caller's date, never a request's value**: a variable of that name would stand where the
        // template calls a function
        if options
            .variables
            .iter()
            .any(|(name, _)| name == "strftime_now")
        {
            return Err(TemplateRefusal::UnknownVariable {
                path: "strftime_now (a template variable cannot replace the environment's date)"
                    .to_owned(),
            });
        }
        for (name, reason) in DECLARED_OPTIONAL_NAMES {
            if *name == "strftime_now" {
                scope.push((
                    (*name).to_owned(),
                    options.today.map_or(Value::Unset(reason), Value::Clock),
                ));
            } else if *name == "tools" && !options.tools.is_empty() {
                scope.push((
                    "tools".to_owned(),
                    Value::list(options.tools.iter().map(Value::of).collect()),
                ));
            } else if let Some((_, given)) = options.variables.iter().find(|(n, _)| n == name) {
                scope.push(((*name).to_owned(), Value::of(given)));
            } else {
                scope.push(((*name).to_owned(), Value::Unset(reason)));
            }
        }
        for (name, given) in &options.variables {
            if DECLARED_OPTIONAL_NAMES
                .iter()
                .any(|(declared, _)| declared == name)
            {
                continue;
            }
            if scope.iter().any(|(existing, _)| existing == name) {
                return Err(TemplateRefusal::UnknownVariable {
                    path: format!(
                        "{name} (a template variable cannot replace the environment's own name)"
                    ),
                });
            }
            scope.push((name.clone(), Value::of(given)));
        }
        Ok(scope)
    }
}

/// The top-level names this build declares and does not supply, each with the capability that would
/// fill it.
///
/// **Every entry is a capability with an owner, not a convenience.** The list grows when a card
/// lands a name this build can answer, and shrinks to nothing when they all have. A template naming
/// something outside this list and outside [`ConversationTemplate::root_scope`]'s supplied names is
/// still refused by name.
const DECLARED_OPTIONAL_NAMES: &[(&str, &str)] = &[
    // Nano reads this optional name alongside response_format. Both are
    // environment-wide. The structured-output grammar owns the schema and
    // does not implicitly copy it into chat markup.
    (
        "json_schema",
        "the template has no schema argument on this request",
    ),
    (
        "tools",
        "this build has no tool-declaration field on the wire — `PromptTurn` carries a role and \
         content only, and the field is `TF-P02-024`'s",
    ),
    (
        "enable_thinking",
        "this build has no request field that turns a model's reasoning mode on or off, so the \
         model's own declared default stands",
    ),
    (
        "preserve_thinking",
        "this build carries no reasoning content on a prior assistant turn, so there is none to \
         preserve or drop",
    ),
    (
        "reasoning_effort",
        "this build has no request field for a reasoning effort, so a template that offers one \
         falls back to its own default",
    ),
    // Muse Glimmer 1.5 30B's template reads the five below, each with `default` or `is defined`
    (
        "strftime_now",
        "the caller handed this rendering no date (`RenderOptions::with_today`), so a template that \
         asks for today's takes its branch for none",
    ),
    (
        "current_date",
        "the request names no current date, so a template that offers one reads today's from \
         `strftime_now` where the caller handed it one",
    ),
    (
        "cutoff_date",
        "the request names no knowledge cutoff, so the template's own default stands",
    ),
    (
        "deferred_render_mode",
        "the request names no rendering of deferred tools, so the template's own default stands",
    ),
    (
        "response_format",
        "this build holds a request's `response_format` to its structured-output grammar and does \
         not hand it to the template; a request names it as a template variable to have the \
         template write it",
    ),
];

/// The per-message keys this build declares and does not supply.
///
/// A message reaches this crate as [`crate::chat::ChatMessage`], which carries a role, content
/// segments, for a tool turn a tool name and for an assistant turn its calls and its reasoning. The two keys below are
/// what a chat template asks of an assistant turn: supplied where the turn carries them, declared and unset elsewhere.
const DECLARED_OPTIONAL_MESSAGE_KEYS: &[(&str, &str)] = &[
    (
        "reasoning_content",
        "this turn carries no reasoning (`ChatMessage::with_reasoning`)",
    ),
    (
        "tool_calls",
        "a `ChatMessage` cannot represent a tool call; the wire field is `TF-P02-024`'s",
    ),
];
