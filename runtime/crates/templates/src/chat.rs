// =============================================================================
// File: chat.rs
// Description: The typed conversation a template renders: roles, message segments, multimodal
//              placeholders and the inputs that fill them.
// Example: let message = ChatMessage::user(vec![MessageSegment::text("hello")])?;
// =============================================================================

//! Chapter 20 puts roles and multimodal placeholders in the template contract. This module is that
//! contract as types rather than as strings, and three of its rules are the reason it exists.
//!
//! **A role is a closed set with one spelling.** [`ChatRole::as_str`] is the only table of role
//! names in this crate; `chatml.rs` renders from it and does not keep a second one. An unknown
//! spelling is [`TemplateRefusal::UnknownRoleSpelling`] and never a nearest match, because a `user`
//! turn rendered as an `assistant` turn is a conversation the caller did not have.
//!
//! **A tool message says which tool.** The constructor refuses a `tool` message without a name and
//! a non-`tool` message with one, so the pairing is a property of the type rather than a check
//! somebody remembers to write.
//!
//! **A placeholder and its input are matched exactly.** Chapter 20's multimodal placeholders are a
//! *sequence assembly* contract: the prompt says where an image goes and the request says which
//! image. A placeholder with no input, and an input with no placeholder, are both refusals —
//! rendering either way produces a prompt that does not describe the request.

use crate::error::{TemplateRefusal, TemplateResult};
use crate::jinja::Value;
use crate::provenance::Provenance;
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::ContentHash;

/// The most messages one conversation may hold.
pub const MAX_MESSAGES: u64 = 512;
/// The most segments one message may hold.
pub const MAX_SEGMENTS_PER_MESSAGE: u64 = 128;
/// The most text bytes one whole conversation may hold.
pub const MAX_CONVERSATION_BYTES: u64 = 1 << 20;
/// The longest tool name a message may carry.
pub const MAX_TOOL_NAME_BYTES: u64 = 64;

/// Who is speaking in one turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub const ALL: &'static [Self] = &[Self::System, Self::User, Self::Assistant, Self::Tool];

    /// The one spelling of each role. `chatml.rs` renders from this and keeps no second table.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }

    /// The wire code: the index in [`Self::ALL`].
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::System => 0,
            Self::User => 1,
            Self::Assistant => 2,
            Self::Tool => 3,
        }
    }

    /// The role a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The role a spelling names, or nothing.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|role| role.as_str() == text)
    }

    /// The role a spelling names, refusing an unknown one.
    pub fn require(text: &str) -> TemplateResult<Self> {
        Self::parse(text).ok_or_else(|| TemplateRefusal::UnknownRoleSpelling {
            spelling: text.to_owned(),
        })
    }
}

impl fmt::Display for ChatRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which roles a template declares a rendering for.
///
/// A template with no `tool` branch is refused a tool message rather than silently dropping it.
/// Built through [`RoleSet::of`], which refuses an empty set: a template that renders no role
/// renders nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleSet(BTreeSet<ChatRole>);

impl RoleSet {
    /// The set of roles named, refusing an empty one.
    pub fn of(roles: &[ChatRole]) -> TemplateResult<Self> {
        if roles.is_empty() {
            return Err(TemplateRefusal::ConversationTooLarge {
                subject: "permitted roles",
                requested: 0,
                allowed: ChatRole::ALL.len() as u64,
            });
        }
        Ok(Self(roles.iter().copied().collect()))
    }

    /// Every role. What a template that renders each turn the same way declares.
    #[must_use]
    pub fn every() -> Self {
        Self(ChatRole::ALL.iter().copied().collect())
    }

    #[must_use]
    pub fn contains(&self, role: ChatRole) -> bool {
        self.0.contains(&role)
    }

    /// The roles, in the order [`ChatRole::code`] puts them.
    pub fn iter(&self) -> impl Iterator<Item = ChatRole> + '_ {
        self.0.iter().copied()
    }

    /// Refuses a role this set does not name.
    pub fn require(&self, role: ChatRole) -> TemplateResult<()> {
        if self.contains(role) {
            return Ok(());
        }
        Err(TemplateRefusal::RoleNotPermitted { role })
    }
}

/// Which non-text modality a placeholder stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Modality {
    Image,
    Audio,
    Video,
}

impl Modality {
    pub const ALL: &'static [Self] = &[Self::Image, Self::Audio, Self::Video];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Image => 0,
            Self::Audio => 1,
            Self::Video => 2,
        }
    }

    /// The modality a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The modality a spelling names, or nothing.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|modality| modality.as_str() == text)
    }

    /// The text a placeholder becomes in the rendered prompt.
    ///
    /// One marker per modality, in one table. The sequence assembly downstream finds the modality
    /// data by the resolved placeholder, not by scanning the text for this string — the marker is
    /// what the tokenizer sees, and the pairing is carried structurally.
    #[must_use]
    pub const fn marker(self) -> &'static str {
        match self {
            Self::Image => "<|image|>",
            Self::Audio => "<|audio|>",
            Self::Video => "<|video|>",
        }
    }
}

impl fmt::Display for Modality {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where one piece of non-text input goes in the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MultimodalPlaceholder {
    modality: Modality,
    index: u32,
}

impl MultimodalPlaceholder {
    #[must_use]
    pub const fn new(modality: Modality, index: u32) -> Self {
        Self { modality, index }
    }

    #[must_use]
    pub const fn modality(&self) -> Modality {
        self.modality
    }

    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }
}

/// One piece of a message: text, or a placeholder for something that is not text.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MessageSegment {
    Text(String),
    Placeholder(MultimodalPlaceholder),
}

impl MessageSegment {
    /// A text segment.
    #[must_use]
    pub fn text(value: &str) -> Self {
        Self::Text(value.to_owned())
    }

    /// A placeholder segment.
    #[must_use]
    pub const fn placeholder(modality: Modality, index: u32) -> Self {
        Self::Placeholder(MultimodalPlaceholder::new(modality, index))
    }

    /// How many bytes this segment contributes to the conversation bound.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        match self {
            Self::Text(text) => text.len() as u64,
            Self::Placeholder(placeholder) => placeholder.modality().marker().len() as u64,
        }
    }
}

/// A structured value a request supplies to a template: a tool declaration, a tool call's
/// arguments, a template variable. JSON's shape. The template language computes with integers
/// only, so any other number is carried as JSON writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TemplateData {
    Text(String),
    Integer(i64),
    /// A number that is no integer, as JSON writes it: a template prints it and never computes with it.
    Decimal(String),
    Bool(bool),
    Null,
    List(Vec<TemplateData>),
    Map(Vec<(String, TemplateData)>),
}

impl TemplateData {
    /// How many bytes of text this holds, the keys of its maps and what a number or a flag is written with included.
    #[must_use]
    pub fn text_bytes(&self) -> u64 {
        let (mut total, mut parts) = (0_u64, vec![self]);
        while let Some(part) = parts.pop() {
            total = total.saturating_add(match part {
                Self::Text(text) | Self::Decimal(text) => text.len() as u64,
                Self::Integer(_) | Self::Bool(_) | Self::Null => 8,
                Self::List(items) => {
                    parts.extend(items);
                    0
                }
                Self::Map(entries) => {
                    parts.extend(entries.iter().map(|(_, value)| value));
                    entries.iter().map(|(key, _)| key.len() as u64).sum()
                }
            });
        }
        total
    }

    /// The member of a map under `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Map(entries) => entries.iter().find(|(name, _)| name == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The text of a text value.
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }
}

/// One function call an assistant turn made, as the conversation history carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// The identifier the client matches a tool result to, empty when absent.
    pub id: String,
    /// The function called.
    pub name: String,
    /// The arguments, a map of name to value.
    pub arguments: TemplateData,
}

/// One turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    role: ChatRole,
    content: Vec<MessageSegment>,
    tool_name: Option<String>,
    pub(crate) tool_call_id: Option<String>,
    tool_calls: Vec<ToolCall>,
    reasoning: Option<String>,
}

impl ChatMessage {
    /// Builds a message, refusing the two pairings that cannot mean anything.
    ///
    /// A `tool` message without a tool name does not say which tool answered; a `user` message with
    /// one claims a pairing the role does not have.
    pub fn new(
        role: ChatRole,
        content: Vec<MessageSegment>,
        tool_name: Option<&str>,
    ) -> TemplateResult<Self> {
        if content.len() as u64 > MAX_SEGMENTS_PER_MESSAGE {
            return Err(TemplateRefusal::ConversationTooLarge {
                subject: "segments in one message",
                requested: content.len() as u64,
                allowed: MAX_SEGMENTS_PER_MESSAGE,
            });
        }
        let tool_name = match (role, tool_name) {
            (ChatRole::Tool, Some(name)) => Some(Self::checked_tool_name(name)?),
            (ChatRole::Tool, None) => return Err(TemplateRefusal::ToolNameRequired),
            (ChatRole::System | ChatRole::User | ChatRole::Assistant, Some(_)) => {
                return Err(TemplateRefusal::ToolNameNotPermitted { role });
            }
            (ChatRole::System | ChatRole::User | ChatRole::Assistant, None) => None,
        };
        Ok(Self {
            role,
            content,
            tool_name,
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning: None,
        })
    }

    /// The same message carrying what an assistant turn thought before it answered. It is a client's text like the
    /// content (ADR-0051), and whether it is written is the template's word. No other role thinks; one is refused.
    pub fn with_reasoning(mut self, reasoning: Option<String>) -> TemplateResult<Self> {
        if reasoning.is_some() && self.role != ChatRole::Assistant {
            return Err(TemplateRefusal::ReasoningNotPermitted { role: self.role });
        }
        self.reasoning = reasoning;
        Ok(self)
    }

    /// What this turn thought, where the history carries it.
    #[must_use]
    pub fn reasoning(&self) -> Option<&str> {
        self.reasoning.as_deref()
    }

    /// The same message carrying the function calls an assistant turn made. Only an assistant turn
    /// makes calls; any other role is refused.
    pub fn with_tool_calls(mut self, calls: Vec<ToolCall>) -> TemplateResult<Self> {
        if !calls.is_empty() && self.role != ChatRole::Assistant {
            return Err(TemplateRefusal::ToolNameNotPermitted { role: self.role });
        }
        self.tool_calls = calls;
        Ok(self)
    }

    /// Retain the client-provided result identifier independently of the function name.
    pub fn with_tool_call_id(mut self, id: Option<String>) -> TemplateResult<Self> {
        if id.is_some() && self.role != ChatRole::Tool {
            return Err(TemplateRefusal::ToolNameNotPermitted { role: self.role });
        }
        self.tool_call_id = id;
        Ok(self)
    }

    /// The function calls this turn made.
    #[must_use]
    pub fn tool_calls(&self) -> &[ToolCall] {
        &self.tool_calls
    }

    /// A system message.
    pub fn system(content: Vec<MessageSegment>) -> TemplateResult<Self> {
        Self::new(ChatRole::System, content, None)
    }

    /// A user message.
    pub fn user(content: Vec<MessageSegment>) -> TemplateResult<Self> {
        Self::new(ChatRole::User, content, None)
    }

    /// An assistant message.
    pub fn assistant(content: Vec<MessageSegment>) -> TemplateResult<Self> {
        Self::new(ChatRole::Assistant, content, None)
    }

    /// A tool result, naming the tool that produced it.
    pub fn tool(name: &str, content: Vec<MessageSegment>) -> TemplateResult<Self> {
        Self::new(ChatRole::Tool, content, Some(name))
    }

    #[must_use]
    pub const fn role(&self) -> ChatRole {
        self.role
    }

    #[must_use]
    pub fn content(&self) -> &[MessageSegment] {
        &self.content
    }

    #[must_use]
    pub fn tool_name(&self) -> Option<&str> {
        self.tool_name.as_deref()
    }

    /// How many bytes this message contributes to the conversation bound.
    pub fn byte_len(&self) -> TemplateResult<u64> {
        let mut total = self
            .tool_name
            .as_ref()
            .map_or(0_u64, |name| name.len() as u64)
            .saturating_add(self.tool_call_id.as_ref().map_or(0, |id| id.len() as u64))
            .saturating_add(self.reasoning.as_ref().map_or(0, |text| text.len() as u64));
        for segment in &self.content {
            total = total.checked_add(segment.byte_len()).ok_or(
                TemplateRefusal::ConversationTooLarge {
                    subject: "text bytes",
                    requested: u64::MAX,
                    allowed: MAX_CONVERSATION_BYTES,
                },
            )?;
        }
        Ok(total)
    }

    fn checked_tool_name(name: &str) -> TemplateResult<String> {
        let legal = !name.is_empty()
            && name.len() as u64 <= MAX_TOOL_NAME_BYTES
            && name.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-' || byte == b'.'
            });
        if legal {
            Ok(name.to_owned())
        } else {
            Err(TemplateRefusal::MalformedToolName)
        }
    }
}

/// One request's conversation, bounded on the way in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conversation {
    messages: Vec<ChatMessage>,
}

impl Conversation {
    /// Builds a conversation, refusing one larger than this crate renders.
    ///
    /// The counts are checked before the vector is kept, and the byte total is accumulated with
    /// checked arithmetic: both numbers come from a client.
    pub fn new(messages: Vec<ChatMessage>) -> TemplateResult<Self> {
        if messages.len() as u64 > MAX_MESSAGES {
            return Err(TemplateRefusal::ConversationTooLarge {
                subject: "messages",
                requested: messages.len() as u64,
                allowed: MAX_MESSAGES,
            });
        }
        let mut total = 0_u64;
        for message in &messages {
            total = total.checked_add(message.byte_len()?).ok_or(
                TemplateRefusal::ConversationTooLarge {
                    subject: "text bytes",
                    requested: u64::MAX,
                    allowed: MAX_CONVERSATION_BYTES,
                },
            )?;
        }
        if total > MAX_CONVERSATION_BYTES {
            return Err(TemplateRefusal::ConversationTooLarge {
                subject: "text bytes",
                requested: total,
                allowed: MAX_CONVERSATION_BYTES,
            });
        }
        Ok(Self { messages })
    }

    #[must_use]
    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    /// Every placeholder in the conversation, in order.
    #[must_use]
    pub fn placeholders(&self) -> Vec<MultimodalPlaceholder> {
        let mut found = Vec::new();
        for message in &self.messages {
            for segment in &message.content {
                if let MessageSegment::Placeholder(placeholder) = segment {
                    found.push(*placeholder);
                }
            }
        }
        found
    }
}

/// One piece of non-text input a request supplies.
///
/// The reference is a content hash rather than the bytes: this crate assembles a prompt and never
/// holds a decoded image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModalityInput {
    modality: Modality,
    index: u32,
    reference: ContentHash,
}

impl ModalityInput {
    #[must_use]
    pub const fn new(modality: Modality, index: u32, reference: ContentHash) -> Self {
        Self {
            modality,
            index,
            reference,
        }
    }

    #[must_use]
    pub const fn modality(&self) -> Modality {
        self.modality
    }

    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }

    #[must_use]
    pub const fn reference(&self) -> &ContentHash {
        &self.reference
    }
}

/// One placeholder, paired with the input that fills it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPlaceholder {
    placeholder: MultimodalPlaceholder,
    reference: ContentHash,
}

impl ResolvedPlaceholder {
    #[must_use]
    pub const fn placeholder(&self) -> MultimodalPlaceholder {
        self.placeholder
    }

    #[must_use]
    pub const fn reference(&self) -> &ContentHash {
        &self.reference
    }

    #[must_use]
    pub const fn modality(&self) -> Modality {
        self.placeholder.modality()
    }

    #[must_use]
    pub const fn index(&self) -> u32 {
        self.placeholder.index()
    }
}

/// Pairs every placeholder with exactly one input, refusing either one without the other.
///
/// `pub(crate)` and called from inside [`crate::template::ConversationTemplate::render`]'s sandbox
/// closure, because the loops below are over counts a client chose.
pub(crate) fn resolve_placeholders(
    conversation: &Conversation,
    inputs: &[ModalityInput],
    session: &mut tenta_processors::SandboxSession,
) -> TemplateResult<Vec<ResolvedPlaceholder>> {
    let mut declared: BTreeSet<(u32, u32)> = BTreeSet::new();
    for input in inputs {
        session.step()?;
        let slot = (input.modality().code(), input.index());
        if !declared.insert(slot) {
            return Err(TemplateRefusal::DuplicateModalitySlot {
                modality: input.modality(),
                index: input.index(),
            });
        }
    }

    let mut seen: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut resolved = Vec::new();
    for placeholder in conversation.placeholders() {
        session.step()?;
        let slot = (placeholder.modality().code(), placeholder.index());
        if !seen.insert(slot) {
            return Err(TemplateRefusal::DuplicateModalitySlot {
                modality: placeholder.modality(),
                index: placeholder.index(),
            });
        }
        let input = inputs
            .iter()
            .find(|input| {
                input.modality() == placeholder.modality() && input.index() == placeholder.index()
            })
            .ok_or(TemplateRefusal::PlaceholderWithoutInput {
                modality: placeholder.modality(),
                index: placeholder.index(),
            })?;
        session.hold(input.reference().digest().len() as u64)?;
        resolved.push(ResolvedPlaceholder {
            placeholder,
            reference: input.reference().clone(),
        });
    }

    for input in inputs {
        session.step()?;
        let slot = (input.modality().code(), input.index());
        if !seen.contains(&slot) {
            return Err(TemplateRefusal::InputWithoutPlaceholder {
                modality: input.modality(),
                index: input.index(),
            });
        }
    }
    Ok(resolved)
}

/// A message's content as the template sees it.
///
/// Text only: one string, a client's text with its provenance. A message that holds a placeholder
/// is a list of parts instead, the shape chat templates test for (`{"type":"text","text":…}`,
/// `{"type":"image"}`): the part for an image carries no client bytes, so the markup a template
/// writes for it is the deployment's own (ADR-0051, ADR-0065 §6).
pub(crate) fn message_content(
    message: &ChatMessage,
    session: &mut tenta_processors::SandboxSession,
) -> TemplateResult<Value> {
    if !message
        .content()
        .iter()
        .any(|segment| matches!(segment, MessageSegment::Placeholder(_)))
    {
        let (text, provenance) = message_text(message, session)?;
        return Ok(Value::Text(text, provenance));
    }
    let mut parts = Vec::with_capacity(message.content().len());
    for segment in message.content() {
        session.step()?;
        let kind = |name: &str| {
            (
                "type".to_owned(),
                Value::Text(name.to_owned(), Provenance::none()),
            )
        };
        parts.push(match segment {
            MessageSegment::Text(value) => {
                session.hold(value.len() as u64)?;
                Value::template_map(vec![
                    kind("text"),
                    (
                        "text".to_owned(),
                        Value::Text(value.clone(), Provenance::whole(value.len())),
                    ),
                ])
            }
            MessageSegment::Placeholder(placeholder) => {
                Value::template_map(vec![kind(placeholder.modality().as_str())])
            }
        });
    }
    Ok(Value::list(parts))
}

/// The text one message's content becomes, with each placeholder replaced by its modality marker.
///
/// One function, used by the ChatML renderer and by the Jinja render environment, so the two
/// cannot disagree about what a placeholder looks like in the prompt.
///
/// The provenance beside it marks every text segment as a client's and every placeholder marker as
/// the deployment's: the marker is what this crate writes for a modality input, so it stays a
/// marker, while a client's text that spells one stays text.
pub(crate) fn message_text(
    message: &ChatMessage,
    session: &mut tenta_processors::SandboxSession,
) -> TemplateResult<(String, Provenance)> {
    let mut text = String::new();
    let mut provenance = Provenance::none();
    for segment in message.content() {
        session.step()?;
        match segment {
            MessageSegment::Text(value) => {
                let start = text.len();
                text.push_str(value);
                provenance.push(start..text.len());
            }
            MessageSegment::Placeholder(placeholder) => {
                text.push_str(placeholder.modality().marker());
            }
        }
    }
    session.hold((text.len() as u64).saturating_add(provenance.byte_size()))?;
    Ok((text, provenance))
}
