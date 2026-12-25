// =============================================================================
// File: tool_calls.rs
// Description: Function calls in a model's answer: the form the model's template has it write them in, found, parsed
//              into OpenAI `tool_calls`, and split out of a stream as the text arrives.
// Example: let calls = ToolSchemas::of(request.tools(), &template.call_format(), request.stop()).reader();
// =============================================================================

//! **What a model writes when it calls a function, and the forms this build reads** ([`CallForm`]).
//!
//! A chat template tells the model how to call a function; the model then writes that form into its answer, and the
//! server's job is to turn it back into structure. **The form is the template's**, read off its source once when it is
//! loaded ([`CallFormat::of_template`]) and never off the model's name: a fine-tune that brings another family's template
//! calls in that family's form.
//!
//! ```text
//! qwen          <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
//! hermes        <tool_call>\n{"name": "NAME", "arguments": {…}}\n</tool_call>; either of the two is read as the other
//! gemma         <|tool_call>call:NAME{KEY:<|"|>TEXT<|"|>,KEY:52.4,KEY:[…],KEY:{…}}<tool_call|>
//! mistral       [TOOL_CALLS]NAME[ARGS]{JSON}, again for each call (NemoChonk Nano's template)
//! muse-glimmer   to=NAME<|message|><atem:function_calls>\n<atem:invoke name="NAME">\n
//!               <atem:parameter name="KEY">VALUE</atem:parameter>\n</atem:invoke>\n</atem:function_calls>, a message a call
//! ```
//!
//! A template whose form is none of these leaves its calls in `content` untouched, which is the honest failure: nothing
//! is invented and nothing is lost, and the start line says so.
//!
//! **What counts as a call.** One for a function the request declared, whose arguments are whole and valid in the form.
//! Everything else stays in `content` as the text it was. A marker the vocabulary holds as a token of its own counts only
//! where the model wrote that token ([`CallFormat::with_tokens`]): a model that spells `[TOOL_CALLS]` out to talk about it
//! wrote text, and a marker spelled inside an argument is part of the argument. One piece of answer text is one token's
//! ([`tenta_request_runtime::dispatch::Delivery`]), so a marker that arrives whole in a piece is the token.
//!
//! **A call the request demands** ([`ForcedCall`]). Its beginning, in the model's form, ends the prompt
//! ([`CallFormat::open`]), so the model goes on inside the call; the reader is handed the same beginning first and reads
//! the call as one the model began itself. What the model writes from there is its own: its arguments are held to no
//! schema.
//!
//! **Types.** Gemma's and Mistral's forms carry their arguments' types; Qwen's XML and Muse Glimmer's write every value as
//! text, and there the type the request declared decides whether it is a string or JSON ([`Declared`]). A number is handed on as the
//! model wrote it, every digit.

use crate::error::{ServingRefusal, ServingResult};
use std::cmp::Reverse;
use tenta_core_types::held_suffix_offset;
pub use tenta_request_runtime::dispatch::ParsedToolCall;
use tenta_structured_output::json::{JsonValue, parse_json};
use tenta_structured_output::limits::GrammarLimits;
use tenta_templates::TemplateData;
use tenta_tokenizer::PromptText;

/// Gemma's string delimiter.
const GEMMA_QUOTE: &str = "<|\"|>";

/// How deep Gemma's arguments may nest, the bound of every JSON document this server reads
/// ([`GrammarLimits::strict`]).
const MOST_NESTED: usize = 32;

/// A form a model writes its function calls in; the module's table shows each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallForm {
    Qwen,
    Hermes,
    Gemma,
    Mistral,
    MuseGlimmer,
}

impl CallForm {
    /// The form's name on the start line.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen => "qwen",
            Self::Hermes => "hermes",
            Self::Gemma => "gemma",
            Self::Mistral => "mistral",
            Self::MuseGlimmer => "muse-glimmer",
        }
    }

    /// The marker that opens a call.
    const fn opener(self) -> &'static str {
        match self {
            Self::Qwen | Self::Hermes => "<tool_call>",
            Self::Gemma => "<|tool_call>",
            Self::Mistral => "[TOOL_CALLS]",
            Self::MuseGlimmer => "<|message|>",
        }
    }

    /// The marker behind which a call is whole; Mistral's form has none, its call ends with its JSON.
    const fn closer(self) -> &'static str {
        match self {
            Self::Qwen | Self::Hermes => "</tool_call>",
            Self::Gemma => "<tool_call|>",
            Self::Mistral => "",
            Self::MuseGlimmer => "</atem:function_calls>",
        }
    }

    /// The markers a vocabulary may hold as tokens of their own.
    const fn markers(self) -> &'static [&'static str] {
        match self {
            Self::Qwen | Self::Hermes => &["<tool_call>", "</tool_call>"],
            Self::Gemma => &["<|tool_call>", "<tool_call|>", GEMMA_QUOTE],
            Self::Mistral => &["[TOOL_CALLS]", "[ARGS]"],
            Self::MuseGlimmer => &["<|message|>"],
        }
    }

    /// A call of the function `NAME` up to its arguments, as the form's templates write one into a history.
    const fn beginning(self) -> &'static str {
        match self {
            Self::Qwen => "<tool_call>\n<function=NAME>\n",
            // the blank behind the colon begins the model's next token
            Self::Hermes => "<tool_call>\n{\"name\": \"NAME\", \"arguments\":",
            Self::Gemma => "<|tool_call>call:NAME{",
            Self::Mistral => "[TOOL_CALLS]NAME[ARGS]",
            Self::MuseGlimmer => {
                " to=NAME<|message|><atem:function_calls>\n<atem:invoke name=\"NAME\">\n"
            }
        }
    }

    /// What a model writes where it goes on behind a whole call to another.
    const fn further(self) -> &'static str {
        match self {
            Self::MuseGlimmer => "<|eom|>",
            _ => self.opener(),
        }
    }
}

/// **A function call a request demands of its answer** (`tool_choice` a function's name, or `required`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ForcedCall {
    /// The function to call; none where the model chooses among several declared ones.
    pub(crate) function: Option<String>,
    /// Whether the answer ends behind that one call (`parallel_tool_calls: false`).
    pub(crate) alone: bool,
}

/// How one model's calls are read: its form, and which of the form's markers its vocabulary holds as tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallFormat {
    form: Option<CallForm>,
    tokens: Vec<&'static str>,
}

impl CallFormat {
    /// The form named, every marker read by its text.
    #[must_use]
    pub(crate) const fn of(form: CallForm) -> Self {
        Self {
            form: Some(form),
            tokens: Vec::new(),
        }
    }

    /// The form a chat template's source writes a call in, none where it is no form this build reads.
    #[must_use]
    pub fn of_template(source: &str) -> Self {
        let holds = |words: &[&str]| words.iter().all(|word| source.contains(word));
        let form = if holds(&["<|tool_call>call:"]) {
            CallForm::Gemma
        } else if holds(&["<atem:function_calls>", "<|message|>"]) {
            CallForm::MuseGlimmer
        } else if holds(&["[TOOL_CALLS]", "[ARGS]"]) && !holds(&["[CALL_ID]"]) {
            CallForm::Mistral
        } else if holds(&["<tool_call>", "<function="]) {
            CallForm::Qwen
        } else if holds(&["<tool_call>", "\"arguments\""])
            || holds(&["<tool_call>", "\\\"arguments\\\""])
        {
            CallForm::Hermes
        } else {
            return Self::default();
        };
        Self::of(form)
    }

    /// The same, each marker `special` answers true for read as the vocabulary's token and never by its text.
    #[must_use]
    pub fn with_tokens(mut self, special: impl Fn(&str) -> bool) -> Self {
        let markers = self.form.map_or(&[][..], CallForm::markers);
        self.tokens = markers.iter().copied().filter(|m| special(m)).collect();
        self
    }

    #[must_use]
    pub(crate) const fn form(&self) -> Option<CallForm> {
        self.form
    }

    /// **Writes the beginning of the call `forced` demands behind `prompt`**, as the model would have written it: up to
    /// its arguments where the function is named, else the marker behind which the model names one. The name is the
    /// client's text.
    pub(crate) fn open(&self, forced: &ForcedCall, prompt: &mut PromptText) -> ServingResult<()> {
        let refused = |reason: &str| {
            Err(ServingRefusal::ChatTemplateLacks {
                field: "tool_choice".to_owned(),
                reason: reason.to_owned(),
            })
        };
        let (form, name) = match (self.form, forced.function.as_deref()) {
            (None, _) => {
                return refused(
                    "this model's chat template writes its calls in no form this build can begin for it; `auto` lets \
                     the model call by itself",
                );
            }
            (Some(CallForm::MuseGlimmer), None) => {
                return refused(
                    "this model writes a call's function before the call itself, so `required` works with one declared \
                     function only; name the function in `tool_choice`, or leave it at `auto`",
                );
            }
            (Some(form), None) => {
                prompt.push_markup(form.opener());
                return Ok(());
            }
            (Some(form), Some(name)) => (form, name),
        };
        for (at, part) in form.beginning().split("NAME").enumerate() {
            if at > 0 {
                prompt.push_content(name);
            }
            prompt.push_markup(part);
        }
        Ok(())
    }

    /// What an answer that is to make one call ends at, a token of the vocabulary: what the model writes where it goes on
    /// to another.
    #[must_use]
    pub(crate) fn further(&self) -> Option<&'static str> {
        self.form.map(CallForm::further)
    }
}

/// What a declared parameter's schema lets its value be, as far as a form that writes every value as text asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Declared {
    /// A string, or a string among others: the text is the value, but for `null` where the schema allows it.
    Text { null: bool },
    /// Never a string.
    Value,
    /// The schema does not say.
    Unsaid,
}

impl Declared {
    /// Reads one parameter's schema; `root` holds the definitions a `$ref` of it names.
    fn of(schema: &TemplateData, root: &TemplateData) -> Self {
        let mut kinds = Vec::new();
        Self::kinds(schema, root, 8, &mut kinds);
        if kinds.contains(&"string") {
            Self::Text {
                null: kinds.contains(&"null"),
            }
        } else if kinds.is_empty() {
            Self::Unsaid
        } else {
            Self::Value
        }
    }

    fn kinds<'s>(
        schema: &'s TemplateData,
        root: &'s TemplateData,
        depth: usize,
        kinds: &mut Vec<&'s str>,
    ) {
        let Some(depth) = depth.checked_sub(1) else {
            return;
        };
        let kind_of = |value: &TemplateData| match value {
            TemplateData::Text(_) => "string",
            TemplateData::Null => "null",
            _ => "value",
        };
        match schema.get("type") {
            Some(TemplateData::Text(kind)) => kinds.push(kind),
            Some(TemplateData::List(named)) => {
                kinds.extend(named.iter().filter_map(TemplateData::as_text));
            }
            _ => {
                kinds.extend(schema.get("const").map(kind_of));
                if let Some(TemplateData::List(values)) = schema.get("enum") {
                    kinds.extend(values.iter().map(kind_of));
                }
            }
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            if let Some(TemplateData::List(parts)) = schema.get(key) {
                for part in parts {
                    Self::kinds(part, root, depth, kinds);
                }
            }
        }
        let named = schema
            .get("$ref")
            .and_then(TemplateData::as_text)
            .and_then(|path| path.strip_prefix("#/"))
            .and_then(|path| path.split('/').try_fold(root, |at, key| at.get(key)));
        if let Some(named) = named {
            Self::kinds(named, root, depth, kinds);
        }
    }

    /// The value `text` stands for, as JSON. What is declared as no string is JSON, or Python's word for it (Qwen3.5's
    /// own template writes `True` and `None` into its history); what is neither stays the text it is.
    fn json(self, text: &str) -> String {
        let word = text.trim();
        match self {
            Self::Text { null: true } if word == "null" => return word.to_owned(),
            Self::Text { .. } => return json_string(text),
            Self::Value | Self::Unsaid => {}
        }
        match (compact_json(word), self, word) {
            (Some(json), _, _) if !json.starts_with('"') => json,
            (_, Self::Value, "True") => "true".to_owned(),
            (_, Self::Value, "False") => "false".to_owned(),
            (_, Self::Value, "None") => "null".to_owned(),
            _ => json_string(text),
        }
    }
}

/// `text` as a JSON string.
fn json_string(text: &str) -> String {
    JsonValue::String(text.to_owned()).to_compact_json()
}

/// `text`, one JSON document, without the blanks between its parts, every number and string as it was written; `None`
/// where it is not one.
fn compact_json(text: &str) -> Option<String> {
    parse_json(text, &GrammarLimits::for_request_body(text.len() as u64)).ok()?;
    let mut out = String::with_capacity(text.len());
    let mut walk = JsonWalk::default();
    for character in text.chars() {
        let quoted = walk.quoted;
        if character.is_ascii() {
            walk.step(character as u8);
        }
        if quoted || !character.is_ascii_whitespace() {
            out.push(character);
        }
    }
    Some(out)
}

/// Where a walk over JSON text stands, a byte at a time; no byte of a longer character is one it reads.
#[derive(Clone, Debug, Default)]
struct JsonWalk {
    depth: usize,
    quoted: bool,
    escaped: bool,
}

impl JsonWalk {
    /// Steps over one byte; true where it closed the outermost object or array.
    fn step(&mut self, byte: u8) -> bool {
        if self.quoted {
            self.quoted = self.escaped || byte != b'"';
            self.escaped = !self.escaped && byte == b'\\';
            return false;
        }
        match byte {
            b'"' => self.quoted = true,
            b'{' | b'[' => self.depth += 1,
            b'}' | b']' => {
                self.depth = self.depth.saturating_sub(1);
                return self.depth == 0;
            }
            _ => {}
        }
        false
    }
}

/// The text of `document`'s member `key` as it was written; `document` is a valid JSON object.
fn raw_member<'text>(document: &'text str, key: &str) -> Option<&'text str> {
    let (mut walk, mut from, mut colon) = (JsonWalk::default(), 0, None);
    for (at, byte) in document.bytes().enumerate() {
        let outer = !walk.quoted && walk.depth == 1;
        match byte {
            b'{' if !walk.quoted && walk.depth == 0 => from = at + 1,
            b':' if outer && colon.is_none() => colon = Some(at),
            b',' | b'}' if outer => {
                let name = colon.and_then(|colon| document.get(from..colon))?;
                if parse_json(name.trim(), &GrammarLimits::strict())
                    .ok()?
                    .as_str()
                    == Some(key)
                {
                    return document.get(colon? + 1..at).map(str::trim);
                }
                (from, colon) = (at + 1, None);
            }
            _ => {}
        }
        walk.step(byte);
    }
    None
}

/// The numbers of `document`, a valid JSON object, as they are written, in order.
pub(crate) fn written_numbers(document: &str) -> Vec<&str> {
    let (mut walk, mut from, mut numbers) = (JsonWalk::default(), None, Vec::new());
    for (at, byte) in document.bytes().enumerate() {
        let begins = !walk.quoted && matches!(byte, b'-' | b'0'..=b'9');
        let goes_on = begins || !walk.quoted && matches!(byte, b'+' | b'.' | b'e' | b'E');
        match from {
            None if begins => from = Some(at),
            Some(start) if !goes_on => {
                numbers.extend(document.get(start..at));
                from = None;
            }
            _ => {}
        }
        walk.step(byte);
    }
    numbers
}

/// The functions a request declared, with what each parameter's value may be, and the form its model calls them in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolSchemas {
    format: CallFormat,
    functions: Vec<(String, Vec<(String, Declared)>)>,
}

impl ToolSchemas {
    /// Reads the declarations (`{"type":"function","function":{"name","parameters":{"properties"}}}`).
    ///
    /// `stop` are the request's stop strings: text that could begin one is held back, so a marker whose end could begin
    /// one arrives in two pieces, and such a marker is read by its text.
    #[must_use]
    pub fn of(tools: &[TemplateData], format: &CallFormat, stop: &[String]) -> Self {
        let functions = tools
            .iter()
            .filter_map(|tool| {
                let function = tool.get("function")?;
                let name = function.get("name")?.as_text()?.to_owned();
                let schema = function.get("parameters");
                let parameters = match schema.and_then(|schema| schema.get("properties")) {
                    Some(TemplateData::Map(properties)) => properties
                        .iter()
                        .map(|(key, own)| (key.clone(), Declared::of(own, schema.unwrap_or(own))))
                        .collect(),
                    _ => Vec::new(),
                };
                Some((name, parameters))
            })
            .collect();
        let mut format = format.clone();
        format
            .tokens
            .retain(|marker| held_suffix_offset(marker, stop) == marker.len());
        Self { format, functions }
    }

    /// The reader of one answer; none where the request declared no function or the model's form is not read.
    #[must_use]
    pub fn reader(&self) -> Option<ToolCallStream> {
        let form = self.format.form.filter(|_| !self.functions.is_empty())?;
        let openers = match form {
            CallForm::MuseGlimmer => self
                .functions
                .iter()
                .flat_map(|(name, _)| {
                    let header = format!("to={name}{}", form.opener());
                    [format!(" {header}"), header]
                })
                .collect(),
            _ => vec![form.opener().to_owned()],
        };
        Some(ToolCallStream {
            schemas: self.clone(),
            form,
            openers,
            text: String::new(),
            tokens: Vec::new(),
            open: None,
        })
    }

    /// The parameters of a declared function.
    fn declared(&self, name: &str) -> Option<&[(String, Declared)]> {
        self.functions
            .iter()
            .find(|(declared, _)| declared == name)
            .map(|(_, parameters)| parameters.as_slice())
    }
}

/// The identifier a call is given on the wire: the request's own number and the call's position,
/// so a stream and the single body of one run name a call the same.
#[must_use]
pub fn call_identifier(request: u64, index: usize) -> String {
    format!("call_{request}_{index}")
}

/// The tags of a form that writes each argument between two of them.
struct Tags {
    parameter: &'static str,
    named: &'static str,
    close: &'static str,
    end: &'static str,
    /// Whether one newline behind the opening tag and one before the closing one are framing.
    framed: bool,
}

const QWEN_TAGS: Tags = Tags {
    parameter: "<parameter=",
    named: ">",
    close: "</parameter>",
    end: "</function>",
    framed: true,
};

const MUSE_TAGS: Tags = Tags {
    parameter: "<atem:parameter name=\"",
    named: "\">",
    close: "</atem:parameter>",
    end: "</atem:invoke>",
    framed: false,
};

impl Tags {
    /// Whether `body` ends inside a parameter's value: what stands there is the value's own text.
    fn inside_a_value(&self, body: &str) -> bool {
        let last = body.rfind(self.parameter);
        last.is_some_and(|at| !body[at..].contains(self.close))
    }

    /// The arguments written in `body`, which holds them and the function's closing tag and nothing behind it.
    ///
    /// A value ends at the closing tag behind which another parameter or the function's end stands, so a value that
    /// holds the closing tag itself is read whole.
    fn arguments(&self, body: &str, declared: &[(String, Declared)]) -> Option<String> {
        let (mut rest, mut members) = (body.trim(), Vec::new());
        while let Some(after) = rest.strip_prefix(self.parameter) {
            let (key, after) = after.split_once(self.named)?;
            let (mut value, after) = after
                .match_indices(self.close)
                .map(|(at, close)| (&after[..at], after[at + close.len()..].trim_start()))
                .find(|(_, after)| {
                    after.starts_with(self.parameter) || after.starts_with(self.end)
                })?;
            if self.framed {
                value = value.strip_prefix('\n').unwrap_or(value);
                value = value.strip_suffix('\n').unwrap_or(value);
            }
            let kind = declared
                .iter()
                .find(|(name, _)| name == key.trim())
                .map_or(Declared::Unsaid, |(_, kind)| *kind);
            members.push(format!("{}:{}", json_string(key.trim()), kind.json(value)));
            rest = after;
        }
        (rest == self.end).then(|| format!("{{{}}}", members.join(",")))
    }
}

/// One thing a reader hands over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamPiece {
    /// Reply text to deliver as it is.
    Content(String),
    /// A call that just completed, and the text it was written in.
    Call(ParsedToolCall, String),
}

/// Takes the reply text piece by piece, a token's text a piece, and separates the calls from it.
///
/// Text that could still open a call waits; text inside an open call waits for its end, because a call is only
/// meaningful whole. What waits and never resolves (a run cut off inside a call) comes back from [`Self::finish`] as
/// reply text.
#[derive(Clone, Debug)]
pub struct ToolCallStream {
    schemas: ToolSchemas,
    form: CallForm,
    /// What opens a call, each ending in the form's opening marker.
    openers: Vec<String>,
    /// Text not handed over yet; an open call's begins with its opener.
    text: String,
    /// Where a marker that is a token of the vocabulary stands in [`Self::text`], in order.
    tokens: Vec<(usize, &'static str)>,
    open: Option<OpenCall>,
}

/// The call the text is inside of.
#[derive(Clone, Debug, Default)]
struct OpenCall {
    /// How long its opener is.
    opener: usize,
    /// How far the text was searched for the call's end.
    searched: usize,
    json: JsonWalk,
}

/// What an open call's text is so far.
enum Read {
    /// Not whole yet.
    More,
    /// A call, whole up to this offset.
    Call(ParsedToolCall, usize),
    /// No call.
    Text,
}

impl ToolCallStream {
    /// Adds reply text and returns what can be delivered now, in order.
    pub fn push(&mut self, piece: &str) -> Vec<StreamPiece> {
        let (start, known) = (self.text.len(), self.tokens.len());
        for marker in &self.schemas.format.tokens {
            let stands = piece.match_indices(marker);
            self.tokens
                .extend(stands.map(|(at, _)| (start + at, *marker)));
        }
        if let Some(found) = self.tokens.get_mut(known..) {
            found.sort_unstable();
        }
        self.text.push_str(piece);
        let mut out = Vec::new();
        loop {
            let Some(mut open) = self.open.take() else {
                let opener = self.next_opener();
                let ready = opener.map_or_else(|| self.settled(), |(at, _)| at);
                if ready > 0 {
                    out.push(StreamPiece::Content(self.take(ready)));
                }
                let Some((_, opener)) = opener else {
                    return out;
                };
                self.open = Some(OpenCall {
                    opener,
                    searched: opener,
                    ..OpenCall::default()
                });
                continue;
            };
            match self.read(&mut open) {
                Read::More => {
                    self.open = Some(open);
                    return out;
                }
                Read::Call(call, end) => {
                    let written = self.take(end);
                    out.push(StreamPiece::Call(call, written));
                }
                Read::Text => out.push(StreamPiece::Content(self.take(open.opener))),
            }
        }
    }

    /// Ends the stream: whatever was waiting is reply text.
    pub fn finish(&mut self) -> String {
        self.open = None;
        self.take(self.text.len())
    }

    /// Takes the text before `end` out.
    fn take(&mut self, end: usize) -> String {
        let rest = self.text.split_off(end);
        self.tokens.retain_mut(|(at, _)| {
            let stays = *at >= end;
            *at = at.saturating_sub(end);
            stays
        });
        std::mem::replace(&mut self.text, rest)
    }

    /// Whether the marker spelled at `at` is one: any spelling of it, but for a token of the vocabulary, which has to be
    /// that token.
    fn stands(&self, marker: &str, at: usize) -> bool {
        let is_token = self.schemas.format.tokens.contains(&marker);
        !is_token || self.tokens.binary_search(&(at, marker)).is_ok()
    }

    /// The first `marker` at or behind `from`.
    fn find(&self, marker: &str, from: usize) -> Option<usize> {
        let mut spelled = self.text.get(from..)?.match_indices(marker);
        spelled
            .find(|(at, _)| self.stands(marker, from + at))
            .map(|(at, _)| from + at)
    }

    /// Where the next call opens, and how long its opener is.
    fn next_opener(&self) -> Option<(usize, usize)> {
        let marker = self.form.opener();
        let of = |opener: &String| {
            let before = opener.len() - marker.len();
            let mut spelled = self.text.match_indices(opener.as_str());
            spelled
                .find(|(at, _)| self.stands(marker, at + before))
                .map(|(at, _)| (at, opener.len()))
        };
        self.openers
            .iter()
            .filter_map(of)
            .min_by_key(|(at, length)| (*at, Reverse(*length)))
    }

    /// How much of the text can open no call, whatever follows. An opener that is one token never begins in one piece and
    /// ends in the next.
    fn settled(&self) -> usize {
        let tokens = &self.schemas.format.tokens;
        let whole = |opener: &&String| tokens.contains(&opener.as_str());
        let spelled: Vec<&String> = self.openers.iter().filter(|o| !whole(o)).collect();
        held_suffix_offset(&self.text, &spelled)
    }

    /// Reads the open call as far as the text goes.
    fn read(&self, open: &mut OpenCall) -> Read {
        if self.form == CallForm::Mistral {
            return self.read_mistral(open);
        }
        let closer = self.form.closer();
        if self.form == CallForm::MuseGlimmer {
            let (said, block) = (
                self.text[open.opener..].trim_start(),
                "<atem:function_calls>",
            );
            if !said.starts_with(block) && !block.starts_with(said) {
                return Read::Text;
            }
        }
        let tags = match self.form {
            CallForm::Qwen | CallForm::Hermes => Some(&QWEN_TAGS),
            CallForm::MuseGlimmer => Some(&MUSE_TAGS),
            CallForm::Gemma | CallForm::Mistral => None,
        };
        let (body, end) = loop {
            let Some(end) = self.find(closer, open.searched) else {
                let mut from = (self.text.len() + 1).saturating_sub(closer.len());
                while !self.text.is_char_boundary(from) {
                    from -= 1;
                }
                open.searched = open.searched.max(from);
                return Read::More;
            };
            let body = &self.text[open.opener..end];
            if !tags.is_some_and(|tags| tags.inside_a_value(body)) {
                break (body, end);
            }
            open.searched = end + closer.len();
        };
        let call = match self.form {
            CallForm::Gemma => self.gemma(open.opener, end),
            CallForm::MuseGlimmer => self.muse(body),
            CallForm::Qwen | CallForm::Hermes | CallForm::Mistral => self.qwen(body),
        };
        call.map_or(Read::Text, |call| Read::Call(call, end + closer.len()))
    }

    /// The inside of a `<tool_call>` block: Qwen's XML, or Hermes' JSON.
    fn qwen(&self, body: &str) -> Option<ParsedToolCall> {
        let body = body.trim();
        if body.starts_with('{') {
            let document = compact_json(body)?;
            let name = raw_member(&document, "name")?;
            let name = parse_json(name, &GrammarLimits::strict()).ok()?;
            let name = name.as_str()?;
            self.schemas.declared(name)?;
            let written =
                raw_member(&document, "arguments").or_else(|| raw_member(&document, "parameters"));
            let arguments = match written {
                None | Some("null") => "{}".to_owned(),
                // some models write the arguments as a string holding JSON
                Some(text) if text.starts_with('"') => {
                    let limits = GrammarLimits::for_request_body(text.len() as u64);
                    compact_json(parse_json(text, &limits).ok()?.as_str()?)?
                }
                Some(object) => object.to_owned(),
            };
            return arguments.starts_with('{').then(|| ParsedToolCall {
                name: name.to_owned(),
                arguments,
            });
        }
        let (name, rest) = body.strip_prefix("<function=")?.split_once('>')?;
        let name = name.trim();
        Some(ParsedToolCall {
            name: name.to_owned(),
            arguments: QWEN_TAGS.arguments(rest, self.schemas.declared(name)?)?,
        })
    }

    /// The body of a Muse Glimmer message to a function, up to the block's closing tag; the function it invokes is the
    /// one the message is to.
    fn muse(&self, body: &str) -> Option<ParsedToolCall> {
        let to = self.text.trim_start().strip_prefix("to=")?;
        let name = to.split_once(self.form.opener())?.0;
        let body = body.trim_start().strip_prefix("<atem:function_calls>")?;
        let body = body.trim_start().strip_prefix("<atem:invoke name=\"")?;
        let rest = body.strip_prefix(name)?.strip_prefix("\">")?;
        Some(ParsedToolCall {
            name: name.to_owned(),
            arguments: MUSE_TAGS.arguments(rest, self.schemas.declared(name)?)?,
        })
    }

    /// `NAME[ARGS]{JSON}`: the call is whole where its JSON closes.
    fn read_mistral(&self, open: &mut OpenCall) -> Read {
        const ARGUMENTS: &str = "[ARGS]";
        let said = &self.text[open.opener..];
        let Some(end) = self.find(ARGUMENTS, open.opener) else {
            let begins = |(name, _): &(String, _)| {
                format!("{name}{ARGUMENTS}").starts_with(said.trim_start())
            };
            return if self.schemas.functions.iter().any(begins) {
                Read::More
            } else {
                Read::Text
            };
        };
        let name = self.text[open.opener..end].trim();
        let written = &self.text[end + ARGUMENTS.len()..];
        let from = self.text.len() - written.trim_start().len();
        if self.schemas.declared(name).is_none() {
            return Read::Text;
        }
        match self.text.as_bytes().get(from) {
            None => return Read::More,
            Some(b'{') => {}
            Some(_) => return Read::Text,
        }
        open.searched = open.searched.max(from);
        let unread = self.text.as_bytes().get(open.searched..);
        for byte in unread.unwrap_or_default() {
            open.searched += 1;
            if open.json.step(*byte) {
                let Some(arguments) = compact_json(&self.text[from..open.searched]) else {
                    return Read::Text;
                };
                let name = name.to_owned();
                return Read::Call(ParsedToolCall { name, arguments }, open.searched);
            }
        }
        Read::More
    }

    /// `call:NAME{…}` between `from` and `end`.
    fn gemma(&self, from: usize, end: usize) -> Option<ParsedToolCall> {
        let body = self.text[from..end].trim_start().strip_prefix("call:")?;
        let (name, _) = body.split_once('{')?;
        let mut arguments = GemmaArguments {
            call: self,
            at: end - body.len() + name.len(),
            end,
            json: String::new(),
        };
        let name = name.trim();
        self.schemas.declared(name)?;
        arguments.value(MOST_NESTED)?;
        arguments.blank();
        (arguments.at == end).then(|| ParsedToolCall {
            name: name.to_owned(),
            arguments: arguments.json,
        })
    }
}

/// Gemma's arguments, read into JSON: its strings stand between two [`GEMMA_QUOTE`]s and nothing in them is escaped, its
/// keys stand bare (or quoted, where the model quotes one), and numbers, flags and `null` are JSON's.
struct GemmaArguments<'call> {
    call: &'call ToolCallStream,
    at: usize,
    end: usize,
    json: String,
}

impl<'call> GemmaArguments<'call> {
    fn rest(&self) -> &'call str {
        &self.call.text[self.at..self.end]
    }

    fn blank(&mut self) {
        self.at = self.end - self.rest().trim_start().len();
    }

    fn takes(&mut self, word: &str) -> bool {
        let stands = self.rest().starts_with(word);
        if stands {
            self.at += word.len();
        }
        stands
    }

    /// The text up to `close`, which is stepped over.
    fn until(&mut self, close: &str) -> Option<&'call str> {
        let end = self.call.find(close, self.at)?;
        let text = self.call.text.get(self.at..end)?;
        self.at = end + close.len();
        (self.at <= self.end).then_some(text)
    }

    fn opens_text(&mut self) -> bool {
        self.call.stands(GEMMA_QUOTE, self.at) && self.takes(GEMMA_QUOTE)
    }

    fn value(&mut self, depth: usize) -> Option<()> {
        let depth = depth.checked_sub(1)?;
        self.blank();
        if self.opens_text() {
            let text = self.until(GEMMA_QUOTE)?;
            self.json.push_str(&json_string(text));
            return Some(());
        }
        let (open, close) = match self.rest().as_bytes().first()? {
            b'{' => ('{', '}'),
            b'[' => ('[', ']'),
            _ => return self.word(),
        };
        self.at += 1;
        self.json.push(open);
        self.blank();
        let mut first = true;
        while !self.rest().starts_with(close) {
            if !first {
                self.takes(",").then_some(())?;
                self.json.push(',');
                self.blank();
            }
            first = false;
            if open == '{' {
                self.key()?;
            }
            self.value(depth)?;
            self.blank();
        }
        self.at += 1;
        self.json.push(close);
        Some(())
    }

    fn key(&mut self) -> Option<()> {
        let key = if self.opens_text() {
            self.until(GEMMA_QUOTE)?
        } else if self.takes("\"") {
            self.until("\"")?
        } else if self.takes("'") {
            self.until("'")?
        } else {
            let bare = self.rest().split([':', '}']).next()?;
            self.at += bare.len();
            Some(bare.trim()).filter(|key| !key.is_empty())?
        };
        self.takes(":").then_some(())?;
        self.json.push_str(&json_string(key));
        self.json.push(':');
        Some(())
    }

    /// A number, a flag or `null`.
    fn word(&mut self) -> Option<()> {
        let written = self.rest().split([',', ']', '}']).next()?;
        self.at += written.len();
        let word = compact_json(written.trim())?;
        // any other JSON text begins with a quote
        (!word.starts_with('"')).then(|| self.json.push_str(&word))
    }
}
