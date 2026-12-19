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
//! to wait is [`tenta_core_types::held_suffix_offset`], the same function
//! `tenta_request_runtime`'s streaming detokenizer holds back stop strings with. There is one
//! definition of it in this tree and both callers reach it.
//!
//! ## A model of channels
//!
//! Muse Glimmer does not think inside one span. Its generation prompt ends with `<|start|>assistant`, and the model
//! writes each message's own header: zero or more thinking messages ` to=self<|message|>…<|eom|>`, each followed by
//! `<|start|>assistant`, then the reply's ` to=user<|message|>…` (the recipient may be left out: a bare `<|message|>`),
//! ended by its `<|eot|>` stop. That is the declared pair (`to=self<|message|>`, `<|eom|><|start|>assistant`) with
//! **reply headers** ([`MUSE_GLIMMER_REPLY_HEADERS`]): where the model's next words could open a message, the splitter
//! decides again, so a further thinking message is thinking, a reply header is framing and dropped, and anything else
//! is reply, whole. The form is declared by name ([`REASONING_SPEC_MUSE_GLIMMER`]), detected from the template's own
//! source as `<think>` is, and only the model's output is read (ADR-0051).

use crate::error::{ServingRefusal, ServingResult};
use crate::ports::PromptText;
use tenta_core_types::{first_marker_match, held_suffix_offset};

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
    markers: Option<(String, String)>,
    /// A model of channels' reply headers (empty for a span of one pair): where a message may open, one of these
    /// begins the reply and is dropped.
    replies: Vec<String>,
}

/// What a declaration may be written as on a command line or in a configuration file.
pub const REASONING_SPEC_NONE: &str = "none";

/// **Muse Glimmer's channels, by name** (TF-P02-141): thinking messages `to=self<|message|>…<|eom|>`, each followed by
/// `<|start|>assistant`, then the reply after one of [`MUSE_GLIMMER_REPLY_HEADERS`] (the release's template and
/// llama.cpp's `muse-glimmer` parser).
pub const REASONING_SPEC_MUSE_GLIMMER: &str = "muse-glimmer";

/// Muse Glimmer's thinking message's header, written by the model after the generation prompt `<|start|>assistant`.
pub const MUSE_GLIMMER_THINKING_HEADER: &str = "to=self<|message|>";

/// What ends a Muse Glimmer thinking message and opens the next message (`<|eom|>` is not a stop).
pub const MUSE_GLIMMER_NEXT_MESSAGE: &str = "<|eom|><|start|>assistant";

/// Muse Glimmer's reply headers: the reply to the user, its recipient written or left out.
pub const MUSE_GLIMMER_REPLY_HEADERS: [&str; 2] = ["to=user<|message|>", "<|message|>"];

impl ReasoningSpan {
    /// No span: the answer is one field, which is what this build did before `TF-P02-022` round 3.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            markers: None,
            replies: Vec::new(),
        }
    }

    /// **Muse Glimmer's channels** ([`REASONING_SPEC_MUSE_GLIMMER`]).
    #[must_use]
    pub fn muse_glimmer() -> Self {
        Self {
            markers: Some((
                MUSE_GLIMMER_THINKING_HEADER.to_owned(),
                MUSE_GLIMMER_NEXT_MESSAGE.to_owned(),
            )),
            replies: MUSE_GLIMMER_REPLY_HEADERS.map(str::to_owned).to_vec(),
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
            markers: Some((open.to_owned(), close.to_owned())),
            replies: Vec::new(),
        })
    }

    /// A declaration as an operator writes it: `none`, a form's name ([`REASONING_SPEC_MUSE_GLIMMER`]), or the two
    /// markers separated by a comma.
    ///
    /// A comma is the separator because neither marker of any chat template in this tree contains
    /// one; a spec that needs one is a spec this build refuses rather than quotes its way around.
    pub fn parse(spec: &str) -> ServingResult<Self> {
        if spec == REASONING_SPEC_NONE {
            return Ok(Self::none());
        }
        if spec == REASONING_SPEC_MUSE_GLIMMER {
            return Ok(Self::muse_glimmer());
        }
        let mut halves = spec.split(',');
        let (Some(open), Some(close), None) = (halves.next(), halves.next(), halves.next()) else {
            return Err(ServingRefusal::ReasoningSpanRefused {
                reason: "is neither `none`, `muse-glimmer` nor exactly two markers separated by one comma",
            });
        };
        Self::declared(open, close)
    }

    /// Whether a deployment declared a span at all.
    #[must_use]
    pub const fn is_declared(&self) -> bool {
        self.markers.is_some()
    }

    /// The opening marker, if one was declared.
    #[must_use]
    pub fn open(&self) -> Option<&str> {
        self.markers.as_ref().map(|(open, _)| open.as_str())
    }

    /// The closing marker, if one was declared.
    #[must_use]
    pub fn close(&self) -> Option<&str> {
        self.markers.as_ref().map(|(_, close)| close.as_str())
    }

    /// How this deployment writes its declaration back out.
    #[must_use]
    pub fn as_spec(&self) -> String {
        if !self.replies.is_empty() {
            return REASONING_SPEC_MUSE_GLIMMER.to_owned();
        }
        match &self.markers {
            None => REASONING_SPEC_NONE.to_owned(),
            Some((open, close)) => format!("{open},{close}"),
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
        let Some(open) = self.open() else {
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

    /// A splitter for one request.
    ///
    /// `opened` is [`Self::opened_by`] over the prompt that request actually sent. A splitter built
    /// with `false` — or on a span nobody declared — puts everything on
    /// [`ReasoningChannel::Content`] and holds nothing back.
    #[must_use]
    pub fn splitter(&self, opened: bool) -> ReasoningSplitter {
        ReasoningSplitter {
            close: if opened {
                self.close().map(str::to_owned)
            } else {
                None
            },
            // A declared span the prompt did not open may still be opened by the model itself: it
            // writes the opener as its first words. Until the first non-blank text says which, the
            // splitter waits (`Self::deciding`).
            deciding: if opened { None } else { self.markers.clone() },
            next: if self.replies.is_empty() {
                None
            } else {
                self.markers.clone()
            },
            replies: self.replies.clone(),
            trim_next: false,
            held: String::new(),
        }
    }
}

/// One request's running split.
///
/// It is fed the emitted text in order and answers, for each piece, how much of it is safe to hand
/// over and on which channel. It never invents text and never reorders it: concatenating everything
/// it returns, in order, yields the emitted text with the closing marker removed.
#[derive(Clone, Debug)]
pub struct ReasoningSplitter {
    /// The marker that ends the span, while the span is still open. `None` once it has closed, and
    /// from the start when there is nothing to split.
    close: Option<String>,
    /// The declared pair, while the prompt did not open the span and the model has not yet said
    /// whether it opens one itself. `None` once decided, and from the start for a split that is
    /// open or has nothing declared.
    deciding: Option<(String, String)>,
    /// A model of channels' pair, decided again after every close: the next message may think again or reply.
    next: Option<(String, String)>,
    /// A model of channels' reply headers, dropped where the reply begins.
    replies: Vec<String>,
    /// The reply's leading blank space is framing (`</think>\n\n`) and is dropped, across pieces.
    trim_next: bool,
    /// Text that may still turn out to be the beginning of the closing marker.
    held: String,
}

impl ReasoningSplitter {
    /// Adds emitted text and returns what may be handed over now, in order.
    ///
    /// An empty answer is an ordinary answer: the piece was the first half of a marker and the rest
    /// has not arrived. A caller writing one frame per committed step writes an empty one, which is
    /// what keeps the frame's sequence and the outbox's sequence the same number.
    pub fn push(&mut self, text: &str) -> Vec<(ReasoningChannel, String)> {
        let mut text = text.to_owned();
        if let Some((open, close)) = self.deciding.clone() {
            self.held.push_str(&text);
            let held = std::mem::take(&mut self.held);
            let trimmed = held.trim_start();
            if trimmed.is_empty() {
                self.held = held;
                return Vec::new();
            }
            if let Some(after) = trimmed.strip_prefix(open.as_str()) {
                // The model opened the span itself: what follows is thinking.
                self.deciding = None;
                self.close = Some(close);
                text = after.to_owned();
            } else if let Some(after) = self
                .replies
                .iter()
                .find_map(|header| trimmed.strip_prefix(header.as_str()))
            {
                // A model of channels opened its reply: the header is framing, what follows is reply, as written.
                let after = after.to_owned();
                self.deciding = None;
                return if after.is_empty() {
                    Vec::new()
                } else {
                    vec![(ReasoningChannel::Content, after)]
                };
            } else if open.starts_with(trimmed)
                || self
                    .replies
                    .iter()
                    .any(|header| header.starts_with(trimmed))
            {
                self.held = held;
                return Vec::new();
            } else {
                // Not an opener: the whole answer is a reply and nothing is divided.
                self.deciding = None;
                return vec![(ReasoningChannel::Content, held)];
            }
        }
        let Some(close) = self.close.clone() else {
            if self.trim_next {
                text = text.trim_start().to_owned();
                self.trim_next = text.is_empty();
                if text.is_empty() {
                    return Vec::new();
                }
            }
            if text.is_empty() {
                return Vec::new();
            }
            return vec![(ReasoningChannel::Content, text)];
        };
        self.held.push_str(&text);
        let markers = [close.as_str()];
        let mut out = Vec::new();
        if let Some((at, _)) = first_marker_match(&self.held, &markers) {
            // The span ends here. What is in front of the marker is thinking, the marker itself is
            // framing and is dropped, and everything behind it is reply — including whatever arrived
            // in this same piece.
            let thinking = self.held.get(..at).unwrap_or_default().to_owned();
            let rest = self
                .held
                .get(at.saturating_add(close.len())..)
                .unwrap_or_default()
                .to_owned();
            self.held.clear();
            self.close = None;
            if !thinking.is_empty() {
                out.push((ReasoningChannel::Reasoning, thinking));
            }
            if let Some(markers) = self.next.clone() {
                // A model of channels: the next message may think again or reply, so it is decided again.
                self.deciding = Some(markers);
                out.extend(self.push(&rest));
                return out;
            }
            let rest = rest.trim_start().to_owned();
            if rest.is_empty() {
                self.trim_next = true;
            } else {
                out.push((ReasoningChannel::Content, rest));
            }
            return out;
        }
        let hold_from = held_suffix_offset(&self.held, &markers);
        let Some(safe) = self.held.get(..hold_from) else {
            return out;
        };
        let safe = safe.to_owned();
        self.held.drain(..hold_from);
        if !safe.is_empty() {
            out.push((ReasoningChannel::Reasoning, safe));
        }
        out
    }

    /// Ends the split and returns whatever was being held back.
    ///
    /// A held suffix that never became the closing marker is text the model produced, and at the end
    /// of the stream there is no later token that could make it anything else. It is handed over on
    /// the channel it was held on — a run cut off by its token budget in the middle of thinking
    /// produced thinking, and calling it a reply would be this module inventing a boundary the model
    /// never wrote.
    pub fn finish(&mut self) -> Vec<(ReasoningChannel, String)> {
        let tail = std::mem::take(&mut self.held);
        if tail.is_empty() {
            return Vec::new();
        }
        // Text held while still deciding whether the model opened a span was never inside one.
        let channel = if self.deciding.take().is_some() {
            ReasoningChannel::Content
        } else {
            ReasoningChannel::Reasoning
        };
        vec![(channel, tail)]
    }

    /// Whether the span is still open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.close.is_some()
    }
}

/// One request's answer, split.
///
/// Held as two strings rather than one string and an offset, because the closing marker is removed
/// and an offset into text that no longer exists is the kind of index that goes wrong later.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitAnswer {
    reasoning: String,
    content: String,
}

impl SplitAnswer {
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

    /// Whether anything landed on the reasoning channel.
    #[must_use]
    pub fn has_reasoning(&self) -> bool {
        !self.reasoning.is_empty()
    }
}
