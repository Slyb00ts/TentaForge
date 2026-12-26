// =============================================================================
// File: reasoning.rs
// Description: The declared reasoning span of a thinking model: whether a prompt opened one, and
//              which half of the answer is the model's thinking rather than its reply.
// Example: let mut split = span.splitter(span.opened_by(&prompt));  // prompt: PromptText
// =============================================================================

//! **A thinking model says two things and this build was handing over one string.**
//!
//! `qwen38-27b-Q4_K_M.gguf`'s own chat template ends the prompt with `<think>\n`, so generation
//! begins *inside* a reasoning span and the model writes `</think>` to leave it. Everything after
//! that is the reply. Until this module the whole of it — the thinking and the reply, with the
//! marker in the middle — arrived in one field, and a client had no way to show one and not the
//! other.
//!
//! ## Why the markers are declared and not derived
//!
//! Nothing in a GGUF file says "this model thinks between these two strings". The vocabulary holds
//! `<think>` and `</think>` as tokens, but being in a vocabulary does not make a token a marker, and
//! a template that mentions a string does not make that string a boundary. Every derivation this
//! module could attempt is pattern-matching on a naming convention, and the cost of getting it wrong
//! is not a missing feature — **it is silently deleting the first half of an answer**, because a
//! split at the wrong string throws that half into a field the client is not showing.
//!
//! So the deployment declares the pair, the same way it declares `--framing` and `--chat-template`,
//! and declaring nothing is the honest default: no split, one field, exactly what this build did
//! before.
//!
//! ## What is measured rather than declared
//!
//! **Whether the span is open at all.** A declared pair does not license a split on its own: the
//! rendered prompt has to end with the opening marker, which is what "the template opened a span and
//! did not close it" looks like from here. A request whose prompt does not — a completion with no
//! chat template, a model whose template writes no opener, a conversation that ended mid-turn — is
//! not split, and the reply is whole. That check is on the text this build actually sent, so it
//! cannot be wrong about a request the way a declaration can be wrong about a model.
//!
//! ## Straddling
//!
//! A marker arrives across token boundaries: `</`, `think`, `>`. The rule for how much of a tail has
//! to wait is the one stop strings are held back by ([`tenta_core_types::held_suffix_offset`]): all
//! that what follows may still make a marker.
//!
//! **A marker the vocabulary holds as one token is that token** ([`ReasoningSpan::with_tokens`]), as a function call's is
//! ([`crate::tool_calls::CallFormat::with_tokens`]): it arrives whole in one piece, so a `[` of the text waits for nothing (on
//! two R9700s with 32 clients each `[` of NemoChonk Nano's thinking stood back until the next token, 172 ms where every other
//! gap was at most 91), and a model that spells `[/THINK]` out in ordinary tokens to talk about it writes text. Where a marker
//! is several tokens it is read by its text.
//!
//! ## A model of channels
//!
//! Muse Glimmer does not think inside one span. Its generation prompt ends with `<|start|>assistant`, and the model
//! writes each message's own header: thinking messages ` to=self<|message|>…`, replies ` to=user<|message|>…` (the
//! recipient may be left out: a bare `<|message|>`) or, beside function calls, ` to=commentary<|message|>…`, and a
//! message to a function; `<|eom|><|start|>assistant` stands between two of them and the turn ends with its `<|eot|>`
//! stop. Where a message opens, the splitter decides again: a thinking message is thinking, a reply's header is framing
//! and dropped ([`MUSE_GLIMMER_REPLY_HEADERS`]), and anything else is reply, whole, which is where a function call is
//! read ([`crate::tool_calls`]).
//!
//! Gemma 4 thinks in a channel, `<|channel>thought\n…\n<channel|>`, which its model opens itself, may leave empty and may
//! open again behind its reply. Both forms are declared by name ([`REASONING_SPEC_MUSE_GLIMMER`],
//! [`REASONING_SPEC_GEMMA`]), detected from the template's own source as `<think>` is, and only the model's output is read
//! (ADR-0051).

use crate::error::{ServingRefusal, ServingResult};
use crate::ports::PromptText;
use crate::tool_calls::{ParsedToolCall, StreamPiece, ToolCallStream};
use std::sync::Arc;
use tenta_core_types::held_suffix_offset;

/// Which half of a thinking model's answer a piece of text belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningChannel {
    /// Inside the span: the model's thinking.
    Reasoning,
    /// After the span, or never in one: the reply.
    Content,
}

impl ReasoningChannel {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reasoning => "reasoning",
            Self::Content => "content",
        }
    }
}

/// The reasoning span a deployment declares, or the declaration that there is none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReasoningSpan {
    form: SpanForm,
    /// The parts of its markers that are tokens of the vocabulary ([`Self::with_tokens`]).
    tokens: Vec<String>,
}

/// How a model marks its thinking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum SpanForm {
    #[default]
    None,
    /// One span between two markers, then the reply.
    Pair { open: String, close: String },
    /// Gemma's thought channel, which its reply may open again.
    Gemma,
    /// Muse Glimmer's messages, each opened by a header of its own.
    MuseGlimmer,
}

/// What a declaration may be written as on a command line or in a configuration file.
pub const REASONING_SPEC_NONE: &str = "none";

/// **Gemma 4's thought channel, by name**: `<|channel>thought\n…\n<channel|>`. The newlines are the template's framing
/// (its history writes them around a turn's reasoning), so they are no part of the thinking.
pub const REASONING_SPEC_GEMMA: &str = "gemma";

/// What opens Gemma's thinking.
pub const GEMMA_THINKING_OPENER: &str = "<|channel>thought\n";

/// The token Gemma's thinking begins with.
const GEMMA_THINKING_MARKER: &str = "<|channel>";

/// What ends Gemma's thinking, with its newline and, where the model leaves that out, without.
const GEMMA_THINKING_ENDS: [&str; 2] = ["\n<channel|>", "<channel|>"];

/// **Muse Glimmer's channels, by name** (TF-P02-141): thinking messages `to=self<|message|>…<|eom|>`, each followed by
/// `<|start|>assistant`, then the reply after one of [`MUSE_GLIMMER_REPLY_HEADERS`] (the release's template and
/// llama.cpp's `muse-glimmer` parser).
pub const REASONING_SPEC_MUSE_GLIMMER: &str = "muse-glimmer";

/// Muse Glimmer's thinking message's header, written by the model after the generation prompt `<|start|>assistant`.
pub const MUSE_GLIMMER_THINKING_HEADER: &str = "to=self<|message|>";

/// What ends a Muse Glimmer message and opens the next one (`<|eom|>` is not a stop).
pub const MUSE_GLIMMER_NEXT_MESSAGE: &str = "<|eom|><|start|>assistant";

/// Muse Glimmer's reply headers: the reply to the user, its recipient written or left out, and what the model says
/// beside its function calls.
pub const MUSE_GLIMMER_REPLY_HEADERS: [&str; 3] = [
    "to=user<|message|>",
    "<|message|>",
    "to=commentary<|message|>",
];

impl ReasoningSpan {
    /// No span: the answer is one field, which is what this build did before `TF-P02-022` round 3.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            form: SpanForm::None,
            tokens: Vec::new(),
        }
    }

    /// **Gemma's thought channel** ([`REASONING_SPEC_GEMMA`]).
    #[must_use]
    pub const fn gemma() -> Self {
        Self {
            form: SpanForm::Gemma,
            tokens: Vec::new(),
        }
    }

    /// **Muse Glimmer's channels** ([`REASONING_SPEC_MUSE_GLIMMER`]).
    #[must_use]
    pub const fn muse_glimmer() -> Self {
        Self {
            form: SpanForm::MuseGlimmer,
            tokens: Vec::new(),
        }
    }

    /// The pair a deployment declares.
    ///
    /// Both halves are refused empty — an empty opener would make every prompt look like it opened a
    /// span and an empty closer would close it before the first token — and the two are refused
    /// equal, because a span whose ends are the same string cannot be told apart from itself.
    pub fn declared(open: &str, close: &str) -> ServingResult<Self> {
        if open.is_empty() || close.is_empty() {
            return Err(ServingRefusal::ReasoningSpanRefused {
                reason: "carries an empty marker, and an empty marker matches every position",
            });
        }
        if open == close {
            return Err(ServingRefusal::ReasoningSpanRefused {
                reason: "opens and closes with the same string, so nothing could tell the two ends \
                         apart",
            });
        }
        Ok(Self {
            form: SpanForm::Pair {
                open: open.to_owned(),
                close: close.to_owned(),
            },
            tokens: Vec::new(),
        })
    }

    /// The same, each part of its markers that `special` answers true for read as the vocabulary's token and never by its text.
    #[must_use]
    pub fn with_tokens(mut self, special: impl Fn(&str) -> bool) -> Self {
        let parts: Vec<&str> = match &self.form {
            SpanForm::None => Vec::new(),
            SpanForm::Pair { open, close } => vec![open, close],
            SpanForm::Gemma => vec![GEMMA_THINKING_MARKER, GEMMA_THINKING_ENDS[1]],
            SpanForm::MuseGlimmer => vec!["<|start|>", "<|message|>", "<|eom|>"],
        };
        let parts = parts.into_iter().filter(|part| special(part));
        self.tokens = parts.map(str::to_owned).collect();
        self
    }

    /// The same for a request with the stop strings `stop`: text that could begin one is held back, so a token whose end could
    /// begin one arrives in two pieces and is read by its text.
    #[must_use]
    pub fn beside_stops(&self, stop: &[String]) -> Self {
        let mut span = self.clone();
        span.tokens
            .retain(|token| held_suffix_offset(token, stop) == token.len());
        span
    }

    /// A declaration as an operator writes it: `none`, a form's name ([`REASONING_SPEC_GEMMA`],
    /// [`REASONING_SPEC_MUSE_GLIMMER`]), or the two markers separated by a comma.
    ///
    /// A comma is the separator because neither marker of any chat template in this tree contains
    /// one; a spec that needs one is a spec this build refuses rather than quotes its way around.
    pub fn parse(spec: &str) -> ServingResult<Self> {
        match spec {
            REASONING_SPEC_NONE => return Ok(Self::none()),
            REASONING_SPEC_GEMMA => return Ok(Self::gemma()),
            REASONING_SPEC_MUSE_GLIMMER => return Ok(Self::muse_glimmer()),
            _ => {}
        }
        let mut halves = spec.split(',');
        let (Some(open), Some(close), None) = (halves.next(), halves.next(), halves.next()) else {
            return Err(ServingRefusal::ReasoningSpanRefused {
                reason: "is neither `none`, `gemma`, `muse-glimmer` nor exactly two markers separated by one comma",
            });
        };
        Self::declared(open, close)
    }

    /// Whether a deployment declared a span at all.
    #[must_use]
    pub const fn is_declared(&self) -> bool {
        !matches!(self.form, SpanForm::None)
    }

    /// The opening marker, if one was declared.
    #[must_use]
    pub fn open(&self) -> Option<&str> {
        match &self.form {
            SpanForm::None => None,
            SpanForm::Pair { open, .. } => Some(open),
            SpanForm::Gemma => Some(GEMMA_THINKING_OPENER),
            SpanForm::MuseGlimmer => Some(MUSE_GLIMMER_THINKING_HEADER),
        }
    }

    /// How this deployment writes its declaration back out.
    #[must_use]
    pub fn as_spec(&self) -> String {
        match &self.form {
            SpanForm::None => REASONING_SPEC_NONE.to_owned(),
            SpanForm::Pair { open, close } => format!("{open},{close}"),
            SpanForm::Gemma => REASONING_SPEC_GEMMA.to_owned(),
            SpanForm::MuseGlimmer => REASONING_SPEC_MUSE_GLIMMER.to_owned(),
        }
    }

    /// Whether this rendered prompt leaves the span open.
    ///
    /// Trailing whitespace is ignored, because a template that opens the span writes a newline after
    /// the marker — Qwen's writes `<think>\n` — and that newline is framing rather than a reason to
    /// answer "no".
    ///
    /// **Only the template opens a span.** The opener must lie wholly in the prompt's markup: a
    /// client whose last turn ends with `<think>` wrote text (ADR-0051), and reading it as the
    /// template's opener would let that client make the answer's first part disappear into the
    /// reasoning channel.
    #[must_use]
    pub fn opened_by(&self, prompt: &PromptText) -> bool {
        let Some(open) = self.open().map(str::trim_end) else {
            return false;
        };
        let trimmed = prompt.as_str().trim_end();
        if !trimmed.ends_with(open) {
            return false;
        }
        let start = trimmed.len() - open.len();
        let end = trimmed.len();
        !prompt
            .content_ranges()
            .iter()
            .any(|range| range.start < end && start < range.end)
    }

    /// The marker a thought begins with, where it is one a vocabulary may hold as a token.
    #[must_use]
    pub fn marker(&self) -> Option<&str> {
        match &self.form {
            SpanForm::Pair { open, .. } => Some(open),
            SpanForm::Gemma => Some(GEMMA_THINKING_MARKER),
            SpanForm::None | SpanForm::MuseGlimmer => None,
        }
    }

    /// What `prompt` needs at its end for an answer without thinking. A thought it leaves open ([`Self::opened_by`]) ends
    /// before anything was thought, written as the templates write an empty thought: the blank a template puts behind the
    /// opener stands before the end too, and twice behind it. Where the model opens its thought itself between two markers
    /// (NemoChonk Nano), the thought is written empty: without one it thinks in the call's place.
    #[must_use]
    pub fn closing(&self, prompt: &PromptText) -> String {
        let text = prompt.as_str();
        if !self.opened_by(prompt) {
            return match &self.form {
                SpanForm::Pair { open, close } if !text.trim_end().ends_with(close) => {
                    format!("{open}{close}")
                }
                _ => String::new(),
            };
        }
        let blank = text.get(text.trim_end().len()..).unwrap_or_default();
        match &self.form {
            SpanForm::None => String::new(),
            SpanForm::Pair { close, .. } => format!("{blank}{close}{blank}{blank}"),
            SpanForm::Gemma => GEMMA_THINKING_ENDS[1].to_owned(),
            SpanForm::MuseGlimmer => MUSE_GLIMMER_NEXT_MESSAGE.to_owned(),
        }
    }

    /// What begins an answer without thinking where the model addresses each message, its thoughts too (Muse Glimmer): the
    /// reply's header, behind which there is no thought to begin. Empty elsewhere.
    #[must_use]
    pub fn reply_opening(&self) -> String {
        match (&self.form, MUSE_GLIMMER_REPLY_HEADERS) {
            (SpanForm::MuseGlimmer, [to_user, ..]) => format!(" {to_user}"),
            _ => String::new(),
        }
    }

    /// The markers the text being read may end at.
    fn ends(&self, reading: Reading) -> Vec<&str> {
        match (&self.form, reading) {
            (SpanForm::Pair { close, .. }, _) => vec![close.as_str()],
            (SpanForm::Gemma, Reading::Reasoning) => GEMMA_THINKING_ENDS.to_vec(),
            // a stray end behind the thinking is markup too
            (SpanForm::Gemma, _) => vec![GEMMA_THINKING_OPENER, GEMMA_THINKING_ENDS[1]],
            (SpanForm::MuseGlimmer, _) => vec![MUSE_GLIMMER_NEXT_MESSAGE],
            (SpanForm::None, _) => Vec::new(),
        }
    }

    /// A splitter for one request.
    ///
    /// `opened` is [`Self::opened_by`] over the prompt that request actually sent. A splitter on a span nobody declared
    /// puts everything on [`ReasoningChannel::Content`] and holds nothing back. A declared span the prompt did not open
    /// may still be opened by the model itself, whose first words are then the opener: until the first text that is not
    /// blank says which, the splitter waits.
    #[must_use]
    pub fn splitter(&self, opened: bool) -> ReasoningSplitter {
        ReasoningSplitter {
            reading: match (self.is_declared(), opened) {
                (false, _) => Reading::Rest,
                (true, true) => Reading::Reasoning,
                (true, false) => Reading::Opening,
            },
            span: Arc::new(self.clone()),
            replied: false,
            trim_next: false,
            held: String::new(),
            tokens: Vec::new(),
        }
    }
}

/// How much of a marker stands at a place of the text held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stands {
    Whole,
    /// All the text there is, which what follows may make the marker.
    Begun,
    No,
}

/// What a splitter's next text is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reading {
    /// Words that may open the thinking or a message.
    Opening,
    /// Thinking, up to its end.
    Reasoning,
    /// Reply, behind which the model may think again.
    Content,
    /// Reply, to the end of the answer.
    Rest,
}

/// One request's running split.
///
/// It is fed the emitted text in order and answers, for each piece, how much of it is safe to hand
/// over and on which channel. It never reorders it: concatenating everything it returns, in order,
/// yields the emitted text with the markers removed, and a blank line between two replies.
#[derive(Clone, Debug)]
pub struct ReasoningSplitter {
    span: Arc<ReasoningSpan>,
    reading: Reading,
    /// Whether reply text was handed over: a later message's reply begins a paragraph.
    replied: bool,
    /// The reply's leading blank space is framing (`</think>\n\n`) and is dropped, across pieces.
    trim_next: bool,
    /// Text that may still turn out to be the beginning of a marker.
    held: String,
    /// Where one of the span's tokens stands in [`Self::held`], in order.
    tokens: Vec<usize>,
}

impl ReasoningSplitter {
    /// Adds emitted text, a token's a piece, and returns what may be handed over now, in order.
    ///
    /// An empty answer is an ordinary answer: the piece was the first half of a marker and the rest
    /// has not arrived. A caller writing one frame per committed step writes an empty one, which is
    /// what keeps the frame's sequence and the outbox's sequence the same number.
    pub fn push(&mut self, text: &str) -> Vec<(ReasoningChannel, String)> {
        let span = Arc::clone(&self.span);
        let (start, known) = (self.held.len(), self.tokens.len());
        for token in &span.tokens {
            let stands = text.match_indices(token.as_str());
            self.tokens.extend(stands.map(|(at, _)| start + at));
        }
        if let Some(found) = self.tokens.get_mut(known..) {
            found.sort_unstable();
        }
        self.held.push_str(text);
        let mut out = Vec::new();
        loop {
            let ends = match self.reading {
                Reading::Opening => {
                    if !self.open(&span) {
                        return out;
                    }
                    continue;
                }
                Reading::Rest => Vec::new(),
                reading => span.ends(reading),
            };
            let (at, which) = self.next_end(&ends);
            self.hand_over(at, &mut out);
            let Some(which) = which else {
                return out;
            };
            let _ = self.take(ends.get(which).map_or(0, |end| end.len()));
            self.reading = match (&span.form, self.reading) {
                (SpanForm::MuseGlimmer, _) => Reading::Opening,
                (SpanForm::Gemma, Reading::Content) if which == 0 => Reading::Reasoning,
                (SpanForm::Gemma, Reading::Reasoning) => {
                    self.trim_next = true;
                    Reading::Content
                }
                (SpanForm::Gemma, reading) => reading,
                _ => {
                    self.trim_next = true;
                    Reading::Rest
                }
            };
        }
    }

    /// How much of `marker` stands at `at`: its text, and each of its tokens where that token was written.
    fn stands(&self, marker: &str, at: usize) -> Stands {
        let text = self.held.get(at..).unwrap_or_default();
        let whole = text.starts_with(marker);
        if !whole && !marker.starts_with(text) {
            return Stands::No;
        }
        let read = marker.len().min(text.len());
        let mut tokens = self
            .span
            .tokens
            .iter()
            .flat_map(|token| marker.match_indices(token.as_str()));
        if tokens.any(|(part, _)| part < read && self.tokens.binary_search(&(at + part)).is_err()) {
            return Stands::No;
        }
        if whole { Stands::Whole } else { Stands::Begun }
    }

    /// Where the first whole marker of `ends` begins, and which it is; without one, how much of the text can begin none
    /// whatever follows.
    fn next_end(&self, ends: &[&str]) -> (usize, Option<usize>) {
        let mut begun = None;
        for (at, _) in self.held.char_indices() {
            for (which, end) in ends.iter().enumerate() {
                match self.stands(end, at) {
                    Stands::Whole => return (at, Some(which)),
                    Stands::Begun => begun = begun.or(Some(at)),
                    Stands::No => {}
                }
            }
        }
        (begun.unwrap_or(self.held.len()), None)
    }

    /// Takes the text before `end` out.
    fn take(&mut self, end: usize) -> String {
        let rest = self.held.split_off(end);
        self.tokens.retain_mut(|at| {
            let stays = *at >= end;
            *at = at.saturating_sub(end);
            stays
        });
        std::mem::replace(&mut self.held, rest)
    }

    /// Reads what opens the text held, and drops it where it is framing; false while it cannot be told yet.
    fn open(&mut self, span: &ReasoningSpan) -> bool {
        let blank = self.held.len() - self.held.trim_start().len();
        let whole = |marker: &str| self.stands(marker, blank) == Stands::Whole;
        let begun = |marker: &str| self.stands(marker, blank) == Stands::Begun;
        let open = span.open().unwrap_or_default();
        let replies: &[&str] = match span.form {
            SpanForm::MuseGlimmer => &MUSE_GLIMMER_REPLY_HEADERS,
            _ => &[],
        };
        if whole(open) {
            let _ = self.take(blank + open.len());
            self.reading = Reading::Reasoning;
        } else if let Some(reply) = replies.iter().find(|reply| whole(reply)) {
            let paragraph = if self.replied { "\n\n" } else { "" };
            let _ = self.take(blank + reply.len());
            self.held.insert_str(0, paragraph);
            for at in &mut self.tokens {
                *at += paragraph.len();
            }
            self.reading = Reading::Content;
        } else if begun(open) || replies.iter().any(|reply| begun(reply)) {
            return false;
        } else {
            // no opener: reply, whole, as a message to a function is
            self.reading = match span.form {
                SpanForm::Gemma | SpanForm::MuseGlimmer => Reading::Content,
                SpanForm::None | SpanForm::Pair { .. } => Reading::Rest,
            };
        }
        true
    }

    /// Hands the held text before `end` over.
    fn hand_over(&mut self, end: usize, out: &mut Vec<(ReasoningChannel, String)>) {
        let mut text = self.take(end);
        if self.reading == Reading::Reasoning {
            if !text.is_empty() {
                out.push((ReasoningChannel::Reasoning, text));
            }
            return;
        }
        if self.trim_next {
            text = text.trim_start().to_owned();
            self.trim_next = text.is_empty();
        }
        if !text.is_empty() {
            self.replied = true;
            out.push((ReasoningChannel::Content, text));
        }
    }

    /// Ends the split and returns whatever was being held back.
    ///
    /// A held suffix that never became the closing marker is text the model produced, and at the end
    /// of the stream there is no later token that could make it anything else. It is handed over on
    /// the channel it was held on — a run cut off by its token budget in the middle of thinking
    /// produced thinking, and calling it a reply would be this module inventing a boundary the model
    /// never wrote. Text held while it could still open the thinking was never inside it.
    pub fn finish(&mut self) -> Vec<(ReasoningChannel, String)> {
        let mut out = Vec::new();
        self.hand_over(self.held.len(), &mut out);
        out
    }

    /// Whether the span is still open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        matches!(self.reading, Reading::Reasoning)
    }
}

/// One request's answer, divided as it arrives: the model's thinking, its reply and the function calls the reply makes.
///
/// One definition for the stream, which sends each piece's division, and for the single body, which joins the same
/// pieces' divisions. A call written inside the thinking stays thinking, but for one the answer ends with: a model that
/// ends its answer there has made the call without closing its thought.
#[derive(Clone, Debug)]
pub(crate) struct AnswerSplitter {
    reasoning: ReasoningSplitter,
    calls: Option<CallReaders>,
    /// What the beginning the prompt wrote was divided into ([`Self::behind`]), for the first piece's division.
    begun: SplitAnswer,
}

/// The readers of one answer's calls.
#[derive(Clone, Debug)]
struct CallReaders {
    reply: ToolCallStream,
    thought: ToolCallStream,
    /// The calls the open thought ends with so far, and the text they were written in, held back until what follows says
    /// whether they are thinking.
    held: (Vec<ParsedToolCall>, String),
}

impl CallReaders {
    /// Reads a piece of the thinking.
    fn think(&mut self, text: &str, answer: &mut SplitAnswer) {
        for piece in self.thought.push(text) {
            let (calls, held) = &mut self.held;
            match piece {
                StreamPiece::Call(call, written) => {
                    calls.push(call);
                    held.push_str(&written);
                }
                StreamPiece::Content(blank) if !calls.is_empty() && blank.trim().is_empty() => {
                    held.push_str(&blank);
                }
                StreamPiece::Content(more) => {
                    calls.clear();
                    answer.reasoning.push_str(&std::mem::take(held));
                    answer.reasoning.push_str(&more);
                }
            }
        }
    }

    /// Ends the thinking, where `acted` with the calls it ends with.
    fn end_thought(&mut self, acted: bool, answer: &mut SplitAnswer) {
        let rest = self.thought.finish();
        let (calls, held) = std::mem::take(&mut self.held);
        if acted && !calls.is_empty() && rest.trim().is_empty() {
            answer.calls.extend(calls);
        } else {
            answer.reasoning.push_str(&held);
            answer.reasoning.push_str(&rest);
        }
    }

    /// Reads a piece of the reply.
    fn reply(&mut self, text: &str, answer: &mut SplitAnswer) {
        for piece in self.reply.push(text) {
            match piece {
                StreamPiece::Content(text) => answer.content.push_str(&text),
                StreamPiece::Call(call, _) => answer.calls.push(call),
            }
        }
    }
}

impl AnswerSplitter {
    /// `calls` is the reader of the request's declared functions ([`crate::tool_calls::ToolSchemas::reader`]).
    #[must_use]
    pub fn new(reasoning: ReasoningSplitter, calls: Option<ToolCallStream>) -> Self {
        let calls = calls.map(|reader| CallReaders {
            reply: reader.clone(),
            thought: reader,
            held: (Vec::new(), String::new()),
        });
        Self {
            reasoning,
            calls,
            begun: SplitAnswer::default(),
        }
    }

    /// The same splitter behind `opening`, the beginning of the answer that its prompt already wrote (a call the request
    /// demands, [`crate::tool_calls::CallFormat::open`], or a reply's header, [`ReasoningSpan::reply_opening`]).
    #[must_use]
    pub fn behind(mut self, opening: &PromptText) -> Self {
        let (text, mut at) = (opening.as_str(), 0);
        for range in opening.content_ranges() {
            let end = range.end;
            for part in [at..range.start, range.clone()] {
                self.begun = self.push(text.get(part).unwrap_or_default());
            }
            at = end;
        }
        self.begun = self.push(text.get(at..).unwrap_or_default());
        self
    }

    /// Divides one piece of the answer, a token's text.
    pub fn push(&mut self, piece: &str) -> SplitAnswer {
        let divided = self.reasoning.push(piece);
        let mut answer = std::mem::take(&mut self.begun);
        answer.join(self.read_calls(divided));
        if let Some(calls) = self.calls.as_mut()
            && !self.reasoning.is_open()
        {
            calls.end_thought(false, &mut answer);
        }
        answer
    }

    /// Ends the answer: what was held back is text, but for the calls an open thought ends with where the answer `ended`,
    /// which a run cut by a budget or a cancellation did not
    /// ([`is_an_end`](tenta_request_runtime::detokenize::StopReason::is_an_end)).
    pub fn finish(&mut self, ended: bool) -> SplitAnswer {
        let divided = self.reasoning.finish();
        let mut answer = std::mem::take(&mut self.begun);
        answer.join(self.read_calls(divided));
        if let Some(calls) = self.calls.as_mut() {
            calls.end_thought(ended && self.reasoning.is_open(), &mut answer);
            answer.content.push_str(&calls.reply.finish());
        }
        answer
    }

    fn read_calls(&mut self, divided: Vec<(ReasoningChannel, String)>) -> SplitAnswer {
        let mut answer = SplitAnswer::default();
        let Some(calls) = self.calls.as_mut() else {
            answer.take(divided);
            return answer;
        };
        for (channel, text) in divided {
            match channel {
                ReasoningChannel::Reasoning => calls.think(&text, &mut answer),
                ReasoningChannel::Content => {
                    calls.end_thought(false, &mut answer);
                    calls.reply(&text, &mut answer);
                }
            }
        }
        answer
    }
}

/// One request's answer, or a piece of it, split.
///
/// Held as two strings rather than one string and an offset, because the closing marker is removed
/// and an offset into text that no longer exists is the kind of index that goes wrong later.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitAnswer {
    reasoning: String,
    content: String,
    calls: Vec<ParsedToolCall>,
}

impl SplitAnswer {
    /// Adds what the next piece was divided into.
    pub fn join(&mut self, next: Self) {
        self.reasoning.push_str(&next.reasoning);
        self.content.push_str(&next.content);
        self.calls.extend(next.calls);
    }

    /// The thinking, the reply and the calls.
    #[must_use]
    pub fn into_parts(self) -> (String, String, Vec<ParsedToolCall>) {
        (self.reasoning, self.content, self.calls)
    }

    /// Accumulates one splitter's answers.
    pub fn take(&mut self, pieces: Vec<(ReasoningChannel, String)>) {
        for (channel, text) in pieces {
            match channel {
                ReasoningChannel::Reasoning => self.reasoning.push_str(&text),
                ReasoningChannel::Content => self.content.push_str(&text),
            }
        }
    }

    /// The model's thinking. Empty when there was no span, which is not the same as an empty span.
    #[must_use]
    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    /// The reply.
    #[must_use]
    pub fn content(&self) -> &str {
        &self.content
    }

    /// The function calls the answer made, in order.
    #[must_use]
    pub fn calls(&self) -> &[ParsedToolCall] {
        &self.calls
    }

    /// Whether anything landed on the reasoning channel.
    #[must_use]
    pub fn has_reasoning(&self) -> bool {
        !self.reasoning.is_empty()
    }
}
