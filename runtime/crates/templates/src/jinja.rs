// =============================================================================
// File: jinja.rs
// Description: A closed, enumerated Jinja subset: every construct listed, every name declared,
//              every loop metered by the sandbox session it is handed.
// Example: evaluate(source, &scope, session)?  // reachable only from inside Sandbox::run
// =============================================================================

//! A chat template is a program that arrives with the model, and chapter 20 puts Jinja among the
//! template forms. The card is blunt about what follows: *"Jinja templates are code. Even a
//! signed template can loop or allocate without end."* So this module implements a subset
//! that is **closed and enumerated**, and meters every step of it.
//!
//! Closed is the property that matters; small is how the closure is kept checkable. The subset grew
//! on 2026-08-26 from the six statements Bielik's 209 bytes need to what
//! `qwen38-27b-Q4_K_M.gguf`'s 8 952 bytes need, and on 2026-12-02 to what Gemma 4 E2B's 18,569
//! bytes need (list literals, adjacent literals joined, `{% set name %}` blocks, `dictsort`, `map`,
//! `list`, `default(value, true)`, `is boolean`, `range`, a map's `get`, a key a map lacks as
//! unsupplied, `and`/`or` answering their deciding operand, equality by value), and on 2026-12-19 to what
//! Muse Glimmer 1.5 30B's 17,034 bytes need (`replace`, `join`, `unique`, `sort(case_sensitive=…)`, `is sameas`, a
//! map's `items()`, `strftime` parsed and refused, an attribute a map lacks as unsupplied, text sliced by its
//! characters, `tojson` written as Python's `json.dumps` writes it), and every addition
//! below is here because a template a model file declares writes it. Nothing was added speculatively, and the rule that
//! anything outside the list is a refusal rather than text passed through did not move.
//!
//! ## The closed set of statements
//!
//! | construct | form |
//! |---|---|
//! | output | `{{ expr }}` |
//! | condition | `{% if cond %}` … `{% elif cond %}` … `{% else %}` … `{% endif %}` |
//! | iteration | `{% for name in expr %}` … `{% endfor %}`, and `{% for k, v in expr %}` |
//! | binding | `{% set name = expr %}`, `{% set namespace.attribute = expr %}` and `{% set name %}` … `{% endset %}` |
//! | macro | `{% macro name(param, param=default) %}` … `{% endmacro %}` |
//! | assistant mark | `{% generation %}` … `{% endgeneration %}`: its body as written (`transformers` marks the assistant's tokens with it; a prompt has no mask) |
//! | comment | `{# … #}` |
//! | whitespace control | `{{-`, `-}}`, `{%-`, `-%}`, `{#-`, `-#}` |
//!
//! **Block whitespace is rendered as `transformers` and llama.cpp render a chat template**
//! (`trim_blocks` and `lstrip_blocks` on): the first newline after a block or comment tag is not
//! output, and the spaces and tabs before such a tag alone on its line are not either. A template
//! that writes its tags on lines of their own (OLMoE's) renders the prompt its model was trained
//! on, not one with a newline a tag.
//!
//! `include`, `extends`, `block`, `import`, `call`, `filter`, `with` and `raw` are **not** here, and
//! a template naming one is [`TemplateRefusal::MalformedSource`] saying so. `{% for %}` has no
//! `else` arm and no inline `if` filter.
//!
//! ## The closed set of expressions
//!
//! Precedence, loosest first, which is Jinja's own order:
//!
//! 1. `X if C else Y`
//! 2. `or`
//! 3. `and`
//! 4. `not`
//! 5. `==` `!=` `<` `>` `<=` `>=` `in` `not in` `is` `is not`
//! 6. `+` `-` (text joins text, a list joins a list, a number adds a number, and a mixed pair is a refusal)
//! 7. `~` (joins the printed form of both sides)
//! 8. unary `-`
//! 9. `|` filters
//! 10. `.name`, `['key']`, `[0]`, `[a:b:c]`, `name(args)`, `.method(args)`
//!
//! There is no `*`, `/`, `//`, `%` or `**`. A list literal `[a, b]` and a dictionary literal `{'a': b}` are here (a
//! dictionary's keys are text; a key written twice keeps its first place and its last value, as Python's); and
//! the only callable things are the named functions below and the macros the template itself defined.
//! `and` and `or` answer the operand that decided them, as Python does; `==` compares by value, never
//! by whose bytes a text is. A subscript or an attribute of a key a map lacks, or of a text, a number, a flag or `none`,
//! is Jinja's undefined (below). A slice reads a list by its items
//! and text by its characters, as Python slices a `str`. A call
//! whose callee is not a plain name — `a.b.c()` beyond the method set, or an expression that
//! evaluates to something callable — does not parse.
//!
//! | closed set | members | anything else |
//! |---|---|---|
//! | filters | `trim` `upper` `lower` `length` `default` `string` `tojson` `items` `safe` `dictsort` `map` `list` `sort` `replace` `join` `unique` | [`TemplateRefusal::UnknownFilter`] |
//! | filter arguments | `default(value, boolean)`, `map(filter)`, `map(attribute=…)`, `replace(old, new)`, `join(separator)`, `sort(attribute=…, case_sensitive=…)`, `unique(case_sensitive=…)` | [`TemplateRefusal::FilterArity`], and a named argument outside these [`TemplateRefusal::UnknownFilter`] naming it (`sort(reverse=…)`) |
//! | tests | `defined` `undefined` `none` `string` `mapping` `iterable` `sequence` `true` `false` `boolean`, and `sameas` against `true`, `false` or `none` | [`TemplateRefusal::UnknownTest`] |
//! | functions | `namespace` `raise_exception` `range` `strftime_now` (the caller's date) | [`TemplateRefusal::UnknownCallable`] |
//! | methods | `startswith` `endswith` `split` `strip` `lstrip` `rstrip` on text, `get` and `items` on a map; `strftime` parsed and refused where reached (no value is a date) | [`TemplateRefusal::UnknownCallable`] |
//! | `loop` | `index0` `index` `first` `last` `length` `previtem` `nextitem` | [`TemplateRefusal::UnknownVariable`] |
//!
//! ## Why an unknown name is still a refusal — and what changed
//!
//! Jinja renders an undefined variable as the empty string. That is exactly wrong here: a template
//! written against a newer environment would render a prompt with a turn missing and nothing would
//! say so. [`TemplateRefusal::UnknownVariable`] is the answer instead, and **that rule is
//! unchanged**: a name the environment does not hold is a refusal, and asking `is defined` about it
//! is a refusal too, because the question is about a name nobody declared.
//!
//! What was added is narrower and is a property of the *environment*, not of the language:
//! [`Value::Unset`]. A name the environment **declares and does not supply** — because the
//! capability behind it does not exist in this build — answers **any test in the closed set**,
//! answers `false` to a truth test, and is replaced by `default(…)`. **Every other use of it is
//! [`TemplateRefusal::OptionalNotSupplied`]**, naming the capability that is missing. Printing it,
//! joining it, iterating it, indexing it, comparing it and taking an attribute of it are all
//! refusals, exactly as before.
//!
//! **What the client's data lacks is read as Jinja reads it** ([`Value::is_undefined`]): a schema without a `type`, and an
//! inline `if` without its `else`. It writes nothing, a text filter reads it as the empty text and it equals nothing but
//! another. Refusing it refused a client's tool for a key every schema may leave out (Gemma 4's template, 2026-12-25).
//! Iterating it, adding it to a text or asking it for a key is still refused by name. A text filter reads any other value
//! as Python's `str()` writes it.
//!
//! A test is included because it is the one construct that cannot produce a prompt with a turn
//! quietly missing: it yields a decision, not text, and the decision it yields is the one real
//! Jinja yields for an undefined name — see [`Test::holds_for_unsupplied`]. Restricting it to
//! `defined` and `undefined` looked stricter and was not: it made every Qwen conversation with a
//! prior assistant turn unrenderable, because that template asks `message.reasoning_content is
//! string` before it asks anything else about the turn.
//!
//! The distinction is *who decided*. In real Jinja every name is implicitly optional, so a typo and
//! a capability gap are the same thing. Here only the names
//! [`crate::template::ConversationTemplate::root_scope`] writes down are optional, each with the
//! reason it is not supplied; everything else is still refused by name. `ADR-0007` carries the
//! argument for and against.
//!
//! ## Why nothing here can run away
//!
//! Every loop in the tokenizer, the parser and the evaluator calls [`SandboxSession::step`]; every
//! byte of output goes through [`SandboxSession::emit`] or, inside a macro, through
//! [`SandboxSession::hold`] on a capture buffer; every value bound into a scope is charged to
//! [`SandboxSession::hold`] and released when the scope pops. **Whatever a step costs beyond itself is
//! spent too**: the text it copies, the parts of a list or a map it walks ([`walk`]), the comparisons of a
//! sort. So the steps bound the time, on a loaded host as on an idle one. [`MAX_NESTING_DEPTH`] is checked
//! *before* recursing, so a template of ten thousand nested `for` blocks is
//! [`TemplateRefusal::NestingTooDeep`] and not a stack overflow, and the same is true of
//! [`MAX_EXPRESSION_DEPTH`] for parentheses and [`MAX_CALL_DEPTH`] for a macro that calls itself.
//!
//! ## Why `evaluate` is not public
//!
//! It takes a [`SandboxSession`], which cannot be constructed outside `tenta-processors`. The only
//! way to reach it is [`crate::template::ConversationTemplate::render`], which runs it inside
//! [`tenta_processors::Sandbox::run`]. That is the unsandboxed path being unrepresentable rather
//! than merely discouraged; the crate root carries the `compile_fail` doctest that proves it.

use crate::error::{TemplateRefusal, TemplateResult};
use crate::provenance::Provenance;
use std::ops::Range;
use std::rc::Rc;
use tenta_processors::SandboxSession;

/// The deepest a template may nest blocks. Checked before recursing.
pub const MAX_NESTING_DEPTH: u32 = 16;

/// The most operands one `+`, `-` or `~` chain may join.
///
/// Parsing is not inside the session — the parser takes no [`SandboxSession`], because it runs
/// before there is anything to meter — so the things it can allocate proportionally to the source
/// need bounds of their own. Bielik's declared template joins six.
pub const MAX_CONCATENATION_OPERANDS: usize = 64;

/// The most lexemes one `{{ }}` or `{% %}` body may hold.
///
/// The parser's second source-proportional allocation. Qwen's longest expression lexes to under
/// thirty.
pub const MAX_EXPRESSION_LEXEMES: usize = 512;

/// The deepest one expression may nest parentheses, calls and subscripts. Checked before recursing.
pub const MAX_EXPRESSION_DEPTH: u32 = 24;

/// The most macros one template may define.
pub const MAX_MACROS: usize = 32;

/// The most `namespace()` objects one evaluation may create. Nothing is freed within a render, so this is a
/// bound on creations; each namespace is charged to the memory budget too ([`NAMESPACE_BYTES`] and its entries).
///
/// Gemma 4's template creates several a message (a tool response flag, the next non-tool turn's scan, one a tool
/// call's arguments, one a model turn's thinking stripped): a chat of 512 messages, the most a conversation holds,
/// renders under this bound and the memory budget (`SandboxBudget::for_content`), 128 rounds of a user turn, a tool
/// call, its response and a model turn with thinking.
pub const MAX_NAMESPACES: usize = 4_096;

/// The bytes one namespace is charged beside its entries': its slot in the store, so that a namespace with no
/// entry still costs the memory budget something.
pub const NAMESPACE_BYTES: u64 = 64;

/// The deepest a list or a map may nest in another. Checked wherever a value is walked, which is before it is kept,
/// so copying or dropping one cannot overflow the stack.
pub const MAX_VALUE_DEPTH: u32 = 256;

/// The entries of a map or a scope one step looks through.
const ENTRIES_A_STEP: u64 = 16;

/// The parts of a value one step walks, or copies from one list to another.
const PARTS_A_STEP: u64 = 4;

/// Why an inline `if` with no `else` that did not hold is unsupplied: Jinja's undefined, which `{{ }}` writes as nothing
/// ([`Statement::Output`]).
const NO_ELSE: &str = "an inline `if` with no `else` did not hold";

/// The deepest a macro may call a macro. Checked before entering the body.
pub const MAX_CALL_DEPTH: u32 = 8;

/// The most arguments one call may carry.
pub const MAX_CALL_ARGUMENTS: usize = 16;

/// Why a subscript of a key a map lacks is unsupplied ([`Value::Unset`]).
const MISSING_KEY: &str = "the map has no such key";

/// Why a key of a text, a number, a flag or `none` is unsupplied: a schema's `additionalProperties` may be a map or `false`.
const NO_KEYS: &str = "the value is no map, so it has no keys";

/// The most integers one `range()` may answer. Gemma 4's template ranges over a conversation's turns.
pub const MAX_RANGE: i64 = 1 << 16;

/// A value the render environment holds.
///
/// A closed set. There is no general "undefined" variant: [`Self::Unset`] is a name the environment
/// *declared* as not supplied, which is a different fact from a name nobody declared — that one is
/// still [`TemplateRefusal::UnknownVariable`] and never becomes a value at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Value {
    /// Text, with the byte ranges of it a client wrote. See [`crate::provenance`]: the ranges ride
    /// along through every operation so the rendered prompt can say which of its bytes are content.
    Text(String, Provenance),
    Number(i64),
    /// A client's number that is no integer, as JSON writes it: printed and compared, never computed with.
    Decimal(String),
    Bool(bool),
    /// Shared: reading a list copies none of its items, so `messages[i].role` costs the same in a chat of any length.
    List(Rc<Vec<Value>>),
    /// A map: each key with the byte ranges of it a client wrote (ADR-0051), and its value. A key
    /// the template or the environment named carries none; a key of request data
    /// ([`Self::of`]) is the client's whole, so `items` and `tojson` keep it content. Shared, as a list is.
    Map(Rc<Vec<(String, Provenance, Value)>>),
    /// Jinja's `none`, and the value of a key that exists and holds nothing.
    None,
    /// A name the environment declares and does not supply, carrying why it is not supplied.
    ///
    /// The only three things a template may do with it: ask `is defined` / `is undefined`, test it
    /// for truth (it is false), and replace it with `default(…)`. Everything else is
    /// [`TemplateRefusal::OptionalNotSupplied`].
    Unset(&'static str),
    /// A `namespace()` object, as an index into the evaluation's namespace store.
    ///
    /// An index rather than a shared cell because a namespace outlives the scope it was created in
    /// — `{% set ns.flag = false %}` inside a loop has to be visible after the loop — and an index
    /// keeps that lifetime explicit without interior mutability.
    Namespace(usize),
    /// `strftime_now`, supplied where the caller handed the rendering a date ([`crate::TemplateDate`]): a template calls
    /// it with a format, asks whether it is defined, or tests it for truth, and nothing else.
    Clock(crate::TemplateDate),
}

/// What a value weighs, as [`walk`] measures it.
struct ValueWeight {
    bytes: u64,
    parts: u64,
    depth: u32,
}

impl Value {
    /// A list of these items.
    pub(crate) fn list(items: Vec<Value>) -> Self {
        Self::List(Rc::new(items))
    }

    /// A map of these entries.
    pub(crate) fn map(entries: Vec<(String, Provenance, Value)>) -> Self {
        Self::Map(Rc::new(entries))
    }

    /// A map whose every key the template or the environment named, none of it a client's.
    pub(crate) fn template_map(entries: Vec<(String, Value)>) -> Self {
        Self::map(
            entries
                .into_iter()
                .map(|(key, value)| (key, Provenance::none(), value))
                .collect(),
        )
    }

    /// A request-supplied structured value as a template value.
    pub(crate) fn of(data: &crate::chat::TemplateData) -> Self {
        use crate::chat::TemplateData;
        match data {
            TemplateData::Text(text) => Self::Text(text.clone(), Provenance::whole(text.len())),
            TemplateData::Integer(number) => Self::Number(*number),
            TemplateData::Decimal(number) => Self::Decimal(number.clone()),
            TemplateData::Bool(flag) => Self::Bool(*flag),
            TemplateData::Null => Self::None,
            TemplateData::List(items) => Self::list(items.iter().map(Self::of).collect()),
            TemplateData::Map(entries) => Self::map(
                entries
                    .iter()
                    .map(|(key, value)| {
                        (key.clone(), Provenance::whole(key.len()), Self::of(value))
                    })
                    .collect(),
            ),
        }
    }

    /// **Whether two values are equal as Jinja compares them**: by what they hold, never by whose bytes they are (a
    /// client's `"system"` equals the template's `'system'`). Walked without recursion.
    fn same(&self, other: &Self) -> bool {
        let mut pairs = vec![(self, other)];
        while let Some(pair) = pairs.pop() {
            match pair {
                (Self::Text(first, _), Self::Text(second, _)) => {
                    if first != second {
                        return false;
                    }
                }
                (Self::List(first), Self::List(second)) => {
                    if first.len() != second.len() {
                        return false;
                    }
                    pairs.extend(first.iter().zip(second.iter()));
                }
                (Self::Map(first), Self::Map(second)) => {
                    if first.len() != second.len() {
                        return false;
                    }
                    for ((key, _, held), (other_key, _, other_held)) in
                        first.iter().zip(second.iter())
                    {
                        if key != other_key {
                            return false;
                        }
                        pairs.push((held, other_held));
                    }
                }
                (first, second) => {
                    if first != second {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// A short name for the kind, for a type-mismatch refusal.
    const fn kind(&self) -> &'static str {
        match self {
            Self::Text(..) => "text",
            Self::Number(_) => "a number",
            Self::Decimal(_) => "a decimal number",
            Self::Bool(_) => "a boolean",
            Self::List(_) => "a list",
            Self::Map(_) => "a map",
            Self::None => "none",
            Self::Unset(_) => "a declared-optional name that was not supplied",
            Self::Namespace(_) => "a namespace",
            Self::Clock(_) => "a clock (`strftime_now`)",
        }
    }

    /// **Whether this is Jinja's undefined**: a key the client's data lacks or an inline `if` without its `else`, which
    /// writes as nothing and equals nothing but itself. A name the environment declares and does not supply is not.
    fn is_undefined(&self) -> bool {
        matches!(self, Self::Unset(NO_ELSE | MISSING_KEY | NO_KEYS))
    }

    /// How many bytes this value holds.
    fn byte_size(&self) -> u64 {
        self.weight(u64::MAX).bytes
    }

    /// How many bytes copying this value copies: a text's, since a list and a map are shared.
    fn text_size(&self) -> u64 {
        match self {
            Self::Text(text, provenance) => {
                (text.len() as u64).saturating_add(provenance.byte_size())
            }
            _ => 0,
        }
    }

    /// How many bytes this value holds, in how many parts and how deep, walked without recursion so a deep value cannot
    /// overflow the stack while being measured, and no further than one part past `most_parts`: a shared list named
    /// twice inside another, over and over, has more parts than any walk finishes.
    fn weight(&self, most_parts: u64) -> ValueWeight {
        let (mut total, mut parts, mut deepest) = (0_u64, 0_u64, 0_u32);
        let mut stack = vec![(self, 0_u32)];
        while let Some((value, depth)) = stack.pop() {
            parts = parts.saturating_add(1);
            deepest = deepest.max(depth);
            if parts > most_parts {
                break;
            }
            let inside = depth.saturating_add(1);
            match value {
                Self::Text(text, provenance) => {
                    total = total
                        .saturating_add(text.len() as u64)
                        .saturating_add(provenance.byte_size());
                }
                Self::Number(_) => total = total.saturating_add(8),
                Self::Decimal(number) => total = total.saturating_add(number.len() as u64),
                Self::Bool(_) => total = total.saturating_add(1),
                // A namespace's bytes are charged where the store holds them, not here, or a
                // namespace passed around would be charged once per copy of the index.
                Self::None | Self::Unset(_) | Self::Namespace(_) | Self::Clock(_) => {}
                Self::List(items) => stack.extend(items.iter().map(|item| (item, inside))),
                Self::Map(entries) => {
                    for (key, provenance, item) in entries.iter() {
                        total = total
                            .saturating_add(key.len() as u64)
                            .saturating_add(provenance.byte_size());
                        stack.push((item, inside));
                    }
                }
            }
        }
        ValueWeight {
            bytes: total,
            parts,
            depth: deepest,
        }
    }

    /// Whether this is a value without parts, whose keys Jinja reads as undefined.
    const fn is_scalar(&self) -> bool {
        matches!(
            self,
            Self::Text(..) | Self::Number(_) | Self::Decimal(_) | Self::Bool(_) | Self::None
        )
    }

    /// Whether this value counts as true in a bare condition.
    ///
    /// [`Self::Unset`] is false, which is the one place a declared-optional name reads as a value
    /// rather than as a refusal. It is what `{% if tools %}` and `{% if loop.previtem %}` need, and
    /// it is bounded by the environment's own list of optional names — see the module docs.
    fn is_truthy(&self) -> bool {
        match self {
            Self::Text(text, _) => !text.is_empty(),
            Self::Number(number) => *number != 0,
            Self::Decimal(_) => true,
            Self::Bool(flag) => *flag,
            Self::List(items) => !items.is_empty(),
            Self::Map(entries) => !entries.is_empty(),
            Self::None | Self::Unset(_) => false,
            Self::Namespace(_) | Self::Clock(_) => true,
        }
    }

    /// The text `{{ }}` writes for this value.
    ///
    /// A list, a map, a namespace and `none` have no rendering: printing a structure produces a
    /// shape nobody chose, and the template meant to index into it. An unsupplied optional name has
    /// none either, and says which capability is missing instead; a key the client's data lacks writes nothing.
    fn render(&self, path: &str) -> TemplateResult<String> {
        Ok(self.render_text(path)?.0)
    }

    /// [`Self::render`] with the provenance of what it writes: a text keeps its own, a number or a
    /// boolean is the template's.
    fn render_text(&self, path: &str) -> TemplateResult<(String, Provenance)> {
        match self {
            Self::Text(text, provenance) => Ok((text.clone(), provenance.clone())),
            Self::Number(number) => Ok((number.to_string(), Provenance::none())),
            Self::Decimal(number) => Ok((number.clone(), Provenance::none())),
            Self::Bool(flag) => Ok((python_flag(*flag).to_owned(), Provenance::none())),
            Self::Unset(_) if self.is_undefined() => Ok((String::new(), Provenance::none())),
            Self::Unset(reason) => Err(TemplateRefusal::OptionalNotSupplied {
                path: path.to_owned(),
                reason,
            }),
            Self::List(_) | Self::Map(_) | Self::None | Self::Namespace(_) | Self::Clock(_) => {
                Err(TemplateRefusal::TypeMismatch {
                    path: path.to_owned(),
                    expected: "something printable",
                    found: self.kind(),
                })
            }
        }
    }

    /// The value itself unless it is an unsupplied optional name, which is a refusal.
    ///
    /// **This is the gate that keeps [`Self::Unset`] from flowing anywhere.** Every operator,
    /// filter and subscript calls it before looking at its operand; the three constructs that are
    /// allowed to see an `Unset` — `is defined`, `is undefined` and `default` — are the three that
    /// do not.
    fn used(&self, path: &str) -> TemplateResult<&Self> {
        match self {
            Self::Unset(reason) => Err(TemplateRefusal::OptionalNotSupplied {
                path: path.to_owned(),
                reason,
            }),
            other => Ok(other),
        }
    }

    /// **This value as a text filter reads it**, Python's `str()`: [`Self::render_text`], and a list, a map and `none` as
    /// Python writes them (`['string', 'null'] | upper`, a schema's list of types).
    fn as_text(&self, path: &str) -> TemplateResult<(String, Provenance)> {
        if !matches!(self, Self::List(_) | Self::Map(_) | Self::None) {
            return self.render_text(path);
        }
        let mut text = String::new();
        self.write_python(&mut text, path)?;
        // the quotes move the bytes, as an escape does in [`Self::to_json`]
        let provenance = if held_has_content(self) {
            Provenance::whole(text.len())
        } else {
            Provenance::none()
        };
        Ok((text, provenance))
    }

    /// Python's `repr()` of this value.
    fn write_python(&self, out: &mut String, path: &str) -> TemplateResult<()> {
        match self {
            Self::Text(text, _) => write_python_string(out, text),
            Self::None => out.push_str("None"),
            Self::List(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.write_python(out, path)?;
                }
                out.push(']');
            }
            Self::Map(entries) => {
                out.push('{');
                for (index, (key, _, item)) in entries.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    write_python_string(out, key);
                    out.push_str(": ");
                    item.write_python(out, path)?;
                }
                out.push('}');
            }
            Self::Number(_)
            | Self::Decimal(_)
            | Self::Bool(_)
            | Self::Unset(_)
            | Self::Namespace(_)
            | Self::Clock(_) => out.push_str(&self.render_text(path)?.0),
        }
        Ok(())
    }

    /// This value written as JSON, for the `tojson` filter.
    fn to_json(&self, path: &str) -> TemplateResult<String> {
        let mut json = String::new();
        self.write_json(&mut json, path)?;
        Ok(json)
    }

    fn write_json(&self, out: &mut String, path: &str) -> TemplateResult<()> {
        match self {
            Self::Text(text, _) => write_json_string(out, text),
            Self::Number(number) => out.push_str(&number.to_string()),
            Self::Decimal(number) => out.push_str(number),
            Self::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Self::None => out.push_str("null"),
            Self::List(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.write_json(out, path)?;
                }
                out.push(']');
            }
            Self::Map(entries) => {
                out.push('{');
                for (index, (key, _, item)) in entries.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    write_json_string(out, key);
                    out.push_str(": ");
                    item.write_json(out, path)?;
                }
                out.push('}');
            }
            Self::Unset(reason) => {
                return Err(TemplateRefusal::OptionalNotSupplied {
                    path: path.to_owned(),
                    reason,
                });
            }
            Self::Namespace(_) | Self::Clock(_) => {
                return Err(TemplateRefusal::TypeMismatch {
                    path: path.to_owned(),
                    expected: "something with a JSON encoding",
                    found: self.kind(),
                });
            }
        }
        Ok(())
    }
}

/// Writes one JSON string literal as Python's `json.dumps(.., ensure_ascii=False)` writes it: the short escapes
/// Python has, every other control character as `\u00XX`, and nothing else.
fn write_json_string(out: &mut String, text: &str) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            control if (control as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

// ---- the closed sets ----------------------------------------------------------------------------

/// The closed filter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Filter {
    Trim,
    Upper,
    Lower,
    Length,
    /// Replaces an unsupplied optional name with the argument (and, under a second argument `true`,
    /// a value that tests false). One of the three constructs that may see a [`Value::Unset`], and
    /// the only one that consumes it.
    Default,
    String,
    ToJson,
    Items,
    /// Identity. There is no autoescaping in this build — a rendered prompt is text handed to a
    /// tokenizer, not HTML — so `safe` marks nothing and changes nothing. It is in the set because
    /// a model file's template writes it and refusing it would refuse the template for a no-op.
    Safe,
    /// A map's `[key, value]` pairs ordered by key, letters compared without case (Jinja's default,
    /// `case_sensitive=false`), keys equal so stay in the map's order. Gemma 4's template walks a
    /// tool's parameters and a call's arguments this way.
    DictSort,
    /// `map('filter')`: the named filter of this set applied to every item of a list. Only a filter
    /// that takes no argument may be named; the alternative `map(attribute=…)` selects one key per map.
    Map,
    /// A list as itself: what `map` answers is already a list, so `| list` keeps it.
    List,
    /// `sort`, `sort(attribute='key')` and `sort(case_sensitive=true)`: a list ordered by its items, or by each map
    /// item's key, stable, text compared without case (Jinja's default, `case_sensitive=false`) or, under
    /// `case_sensitive=true`, by code point as Python compares it, a boolean as Python's number. Every key must be text or
    /// every key a number; `reverse` is not here. Qwen4-35B-A3B's template orders a turn's pending items by their
    /// `position` this way, Muse Glimmer's its recipients by code point.
    Sort,
    /// `replace(old, new)`: every occurrence of a non-empty `old` replaced by `new`, left to right and never
    /// overlapping, as Python's `str.replace`; an empty `old` and a `count` are not here. **Provenance**: the bytes
    /// kept keep theirs, and a replacement's bytes are a client's where any byte of the occurrence it replaced was
    /// (else `new`'s own), so a template cannot turn a client's spelling into its own markup by replacing it. Muse
    /// Glimmer's template breaks every `<|` of a client's text this way.
    Replace,
    /// `join` and `join(separator)`: a list's items printed (as `~` prints them) and joined by the separator (empty
    /// by default), each item's provenance and the separator's kept where they land; `attribute` is not here.
    Join,
    /// `unique` and `unique(case_sensitive=true)`: a list's items, each the first of those equal to it, in order;
    /// text compared without case unless `case_sensitive=true` (Jinja's default is without), a boolean as Python's
    /// number (`1` and `true` are one item, as a Python set holds them). Only text, numbers, booleans and `none`
    /// are compared; `attribute` is not here.
    Unique,
}

impl Filter {
    const ALL: &'static [(&'static str, Self)] = &[
        ("trim", Self::Trim),
        ("upper", Self::Upper),
        ("lower", Self::Lower),
        ("length", Self::Length),
        ("default", Self::Default),
        ("string", Self::String),
        ("tojson", Self::ToJson),
        ("items", Self::Items),
        ("safe", Self::Safe),
        ("dictsort", Self::DictSort),
        ("map", Self::Map),
        ("list", Self::List),
        ("sort", Self::Sort),
        ("replace", Self::Replace),
        ("join", Self::Join),
        ("unique", Self::Unique),
    ];

    fn parse(name: &str) -> TemplateResult<Self> {
        Self::ALL
            .iter()
            .find(|(spelling, _)| *spelling == name)
            .map(|(_, filter)| *filter)
            .ok_or_else(|| TemplateRefusal::UnknownFilter {
                name: name.to_owned(),
            })
    }

    /// The fewest and the most positional arguments this filter takes. A call outside them is a refusal.
    const fn arity(self) -> (usize, usize) {
        match self {
            Self::Default => (1, 2),
            Self::Map => (1, 1),
            Self::Replace => (2, 2),
            Self::Join => (0, 1),
            _ => (0, 0),
        }
    }

    /// The named arguments this filter reads. Any other name is refused by name, never ignored.
    const fn keywords(self) -> &'static [&'static str] {
        match self {
            Self::Sort => &["attribute", "case_sensitive"],
            Self::Unique => &["case_sensitive"],
            Self::Map => &["attribute"],
            _ => &[],
        }
    }
}

/// **What `unique` compares an item by**: `none`, a number (a boolean as Python's 0 or 1), or text (lowered unless
/// the comparison is case-sensitive).
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UniqueKey {
    None,
    Number(i64),
    Text(String),
}

/// **What `sort` compares an item by**: a number (a boolean as Python's 0 or 1), or text lowered.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SortKey {
    Number(i64),
    Text(String),
}

/// The closed test set: what may follow `is` or `is not`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Test {
    Defined,
    Undefined,
    None,
    String,
    Mapping,
    Iterable,
    /// Jinja's `sequence`: anything with a length and an item access (a string, a list, a mapping; an unsupplied name too, like `iterable`).
    Sequence,
    True,
    False,
    /// `true` or `false` itself, not a value that merely tests as one.
    Boolean,
    /// `x is sameas y`: Python's `is`, which this subset answers only where identity is a value's own, against
    /// `true`, `false` or `none` (`0 is sameas false` is false, as in Python); any other argument is refused. Muse
    /// Glimmer's template tells a tool's written `defer_loading: false` from one it lacks this way.
    SameAs,
}

impl Test {
    const ALL: &'static [(&'static str, Self)] = &[
        ("defined", Self::Defined),
        ("undefined", Self::Undefined),
        ("none", Self::None),
        ("string", Self::String),
        ("mapping", Self::Mapping),
        ("iterable", Self::Iterable),
        ("sequence", Self::Sequence),
        ("true", Self::True),
        ("false", Self::False),
        ("boolean", Self::Boolean),
        ("sameas", Self::SameAs),
    ];

    fn parse(name: &str) -> TemplateResult<Self> {
        Self::ALL
            .iter()
            .find(|(spelling, _)| *spelling == name)
            .map(|(_, test)| *test)
            .ok_or_else(|| TemplateRefusal::UnknownTest {
                name: name.to_owned(),
            })
    }

    /// What this test answers about a name the environment declared and did not supply.
    ///
    /// A test is the one thing a template can do with such a name that produces a decision rather
    /// than text, so it is the one thing that cannot render a prompt with a turn quietly missing.
    /// Every answer here is the answer real Jinja gives for its `Undefined`, checked against
    /// `jinja2` 3.1.6 and recorded in `evidence/TF-P02-022/raw/`. `iterable` is `true` there because
    /// `Undefined` has an `__iter__` that raises when it runs; the same holds here, one step later
    /// and by name — iterating an unsupplied optional is
    /// [`TemplateRefusal::OptionalNotSupplied`], not an empty loop.
    const fn holds_for_unsupplied(self) -> bool {
        matches!(self, Self::Undefined | Self::Iterable | Self::Sequence)
    }

    /// Whether this test reads an argument (`is sameas false`). Every other test takes none.
    const fn takes_argument(self) -> bool {
        matches!(self, Self::SameAs)
    }

    fn holds(self, value: &Value, argument: Option<&Value>) -> bool {
        if let Value::Unset(_) = value {
            return self.holds_for_unsupplied();
        }
        match self {
            Self::SameAs => matches!(
                (value, argument),
                (Value::Bool(true), Some(Value::Bool(true)))
                    | (Value::Bool(false), Some(Value::Bool(false)))
                    | (Value::None, Some(Value::None))
            ),
            Self::Defined => true,
            Self::Undefined => false,
            Self::None => matches!(value, Value::None),
            Self::String => matches!(value, Value::Text(..)),
            Self::Mapping => matches!(value, Value::Map(_)),
            // Jinja counts a string as iterable, and the ordering of a template's own arms is what
            // separates the two — `content is string` is asked first in every template that asks
            // both. Answering `false` here would make that ordering matter in the other direction.
            Self::Iterable | Self::Sequence => {
                matches!(value, Value::Text(..) | Value::List(_) | Value::Map(_))
            }
            Self::True => matches!(value, Value::Bool(true)),
            Self::False => matches!(value, Value::Bool(false)),
            Self::Boolean => matches!(value, Value::Bool(_)),
        }
    }
}

/// The closed set of named functions. Macros are the other callables, and they are defined by the
/// template itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    /// Builds a mutable object whose attributes survive the scope they were assigned in.
    Namespace,
    /// Ends the rendering with the message the template wrote.
    RaiseException,
    /// `range(stop)` and `range(start, stop)`: the integers from `start` (zero) below `stop`, at most
    /// [`MAX_RANGE`] of them. Gemma 4's template scans the turns after one by position this way.
    Range,
    /// `strftime_now(format)`: the date the caller handed the rendering, written by the format
    /// ([`crate::TemplateDate::format`]); where none was handed, the name is unsupplied and the call refused by it.
    StrftimeNow,
}

impl Function {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "namespace" => Some(Self::Namespace),
            "raise_exception" => Some(Self::RaiseException),
            "range" => Some(Self::Range),
            "strftime_now" => Some(Self::StrftimeNow),
            _ => None,
        }
    }
}

/// The closed set of methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    StartsWith,
    EndsWith,
    /// `text.split(separator)`: the pieces between every occurrence of a non-empty separator, as
    /// Python splits them. A chat template reads a turn's reasoning out of its content this way.
    Split,
    /// `text.strip(chars)`, `lstrip`, `rstrip`: the given characters removed from both ends, the
    /// start or the end; with no argument, whitespace, as Python strips it.
    Strip,
    LeftStrip,
    RightStrip,
    /// `map.get(key)` and `map.get(key, default)`: the key's value, or the default (`none`) where the
    /// map has no such key, as Python's `dict.get` answers. The one way to read a key a map may lack.
    Get,
    /// `map.items()`: the map's `[key, value]` pairs in its own order, as the `items` filter answers them. Muse
    /// Glimmer's template walks a call's arguments this way.
    Items,
    /// `date.strftime(format)`: **parsed, and refused wherever it is reached**, since no value of this build is a
    /// date (a request's timestamp is text). Muse Glimmer's template writes it in a branch for a message's timestamp
    /// object, which no request here reaches, and refusing the spelling would refuse the whole template.
    Strftime,
}

impl Method {
    fn parse(name: &str) -> TemplateResult<Self> {
        match name {
            "startswith" => Ok(Self::StartsWith),
            "endswith" => Ok(Self::EndsWith),
            "split" => Ok(Self::Split),
            "strip" => Ok(Self::Strip),
            "lstrip" => Ok(Self::LeftStrip),
            "rstrip" => Ok(Self::RightStrip),
            "get" => Ok(Self::Get),
            "items" => Ok(Self::Items),
            "strftime" => Ok(Self::Strftime),
            other => Err(TemplateRefusal::UnknownCallable {
                name: other.to_owned(),
            }),
        }
    }
}

/// A binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinaryOp {
    Add,
    Subtract,
    /// `~`: joins the printed form of both sides.
    Join,
    Equals,
    NotEquals,
    Less,
    Greater,
    LessOrEqual,
    GreaterOrEqual,
    In,
    NotIn,
    And,
    Or,
}

// ---- the expression tree -------------------------------------------------------------------------

/// One argument of a call: positional, or named as `name=value`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Argument {
    name: Option<String>,
    value: Node,
}

/// One node of an expression.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Node {
    Text(String),
    Number(i64),
    Bool(bool),
    None,
    Name(String),
    /// A parenthesised comma-separated list, or a list literal `[a, b]`: a list of its items.
    Tuple(Vec<Node>),
    /// A dictionary literal `{k: v, ...}`: its keys (text) and values in the order written.
    Map(Vec<(Node, Node)>),
    Attribute {
        base: Box<Node>,
        name: String,
    },
    Index {
        base: Box<Node>,
        key: Box<Node>,
    },
    Slice {
        base: Box<Node>,
        start: Option<Box<Node>>,
        stop: Option<Box<Node>>,
        step: Option<Box<Node>>,
    },
    Filtered {
        base: Box<Node>,
        filter: Filter,
        name: String,
        arguments: Vec<Node>,
        /// The named arguments, each one of [`Filter::keywords`], each at most once.
        keywords: Vec<(String, Node)>,
    },
    /// A call whose callee is a plain name: a function of [`Function`] or a macro.
    Call {
        name: String,
        arguments: Vec<Argument>,
    },
    MethodCall {
        base: Box<Node>,
        method: Method,
        arguments: Vec<Node>,
    },
    Negate(Box<Node>),
    Not(Box<Node>),
    Binary {
        op: BinaryOp,
        left: Box<Node>,
        right: Box<Node>,
    },
    Tested {
        base: Box<Node>,
        test: Test,
        negated: bool,
        /// The argument of a test that reads one ([`Test::takes_argument`]).
        argument: Option<Box<Node>>,
    },
    Conditional {
        then: Box<Node>,
        condition: Box<Node>,
        otherwise: Option<Box<Node>>,
    },
}

impl Node {
    // A loop filter must mention its own binding. Otherwise retain the
    // conditional iterable semantics, including refusal on a false branch
    // that has no else. Attribute names and string literals are not bindings.
    fn refers_to(&self, name: &str) -> bool {
        let reads = |n: &Node| n.refers_to(name);
        match self {
            Self::Text(_) | Self::Number(_) | Self::Bool(_) | Self::None => false,
            Self::Name(n) => n == name,
            Self::Tuple(nodes) => nodes.iter().any(reads),
            Self::Map(fields) => fields.iter().any(|(k, v)| reads(k) || reads(v)),
            Self::Attribute { base, .. } | Self::Negate(base) | Self::Not(base) => reads(base),
            Self::Index { base, key }
            | Self::Binary {
                left: base,
                right: key,
                ..
            } => reads(base) || reads(key),
            Self::Slice {
                base,
                start,
                stop,
                step,
            } => {
                reads(base)
                    || [start, stop, step]
                        .into_iter()
                        .any(|n| n.as_deref().is_some_and(reads))
            }
            Self::Filtered {
                base,
                arguments,
                keywords,
                ..
            } => {
                reads(base) || arguments.iter().any(reads) || keywords.iter().any(|(_, v)| reads(v))
            }
            Self::Call { arguments, .. } => arguments.iter().any(|arg| reads(&arg.value)),
            Self::MethodCall {
                base, arguments, ..
            } => reads(base) || arguments.iter().any(reads),
            Self::Tested { base, argument, .. } => {
                reads(base) || argument.as_deref().is_some_and(reads)
            }
            Self::Conditional {
                then,
                condition,
                otherwise,
            } => reads(then) || reads(condition) || otherwise.as_deref().is_some_and(reads),
        }
    }
}

/// One expression together with the source it was written as, for a refusal that has to quote it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Expression {
    root: Node,
    spelling: String,
}

/// What a `{% set %}` binds to.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SetTarget {
    Name(String),
    /// `{% set ns.attribute = … %}`, which only a `namespace()` accepts.
    Attribute {
        object: String,
        attribute: String,
    },
}

/// One macro definition.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MacroDefinition {
    name: String,
    parameters: Vec<(String, Option<Expression>)>,
    body: Rc<Vec<Statement>>,
}

/// One node of the parsed template.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Statement {
    Text(String),
    Output(Expression),
    If {
        arms: Vec<(Expression, Vec<Statement>)>,
        otherwise: Option<Vec<Statement>>,
    },
    For {
        names: Vec<String>,
        iterable: Expression,
        predicate: Option<Expression>,
        body: Vec<Statement>,
    },
    Set {
        target: SetTarget,
        value: Expression,
    },
    /// `{% set name %}…{% endset %}`: the body's output, with its provenance, bound to `name`.
    SetBlock {
        name: String,
        body: Vec<Statement>,
    },
    Macro(MacroDefinition),
}

/// What a tag opened with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TagKind {
    Output,
    Statement,
    Comment,
}

/// One lexical token of the template text.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Token {
    kind: TokenKind,
    at: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TokenKind {
    Text(String),
    Output(String),
    Statement(String),
}

/// One lexeme of an expression.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Lexeme {
    Name(String),
    Text(String),
    Number(i64),
    Symbol(&'static str),
}

/// Evaluates one template into the session's output.
///
/// `scope` is the root environment. It is a slice rather than a map so the order the caller built
/// it in is the order a refusal reports, and because the environment is small and fixed.
/// What it returns is the byte ranges of the session's output that a client wrote — content, as
/// opposed to the template's own text and markers — in order.
pub(crate) fn evaluate(
    source: &str,
    scope: &[(String, Value)],
    session: &mut SandboxSession,
) -> TemplateResult<Vec<Range<usize>>> {
    session.read(source.len() as u64)?;
    let tokens = tokenize(source, session)?;
    let mut cursor = 0_usize;
    let statements = parse_block(&tokens, &mut cursor, 0, None, session)?;
    if cursor != tokens.len() {
        let at = tokens.get(cursor).map_or(0, |token| token.at);
        return Err(TemplateRefusal::UnbalancedBlock {
            at,
            expected: "a block opener before it",
        });
    }
    for (_, value) in scope {
        keep(session, value)?;
    }
    let mut machine = Machine {
        session,
        scopes: vec![LexicalScope {
            names: scope.to_vec(),
            ..LexicalScope::default()
        }],
        macros: Vec::new(),
        namespaces: Vec::new(),
        capture: Vec::new(),
        call_depth: 0,
        content: Provenance::none(),
    };
    machine.execute(&statements, 0)?;
    Ok(machine.content.ranges().to_vec())
}

/// Spends the steps of reading `value` whole, its parts and every text in it.
fn walk(session: &mut SandboxSession, value: &Value) -> TemplateResult<()> {
    let weight = weighed(session, value)?;
    session.read(weight.bytes)?;
    Ok(())
}

/// Charges a value the evaluation binds: the memory it holds, and the look at its parts. Answers its bytes, for the
/// release.
fn keep(session: &mut SandboxSession, value: &Value) -> TemplateResult<u64> {
    let weight = weighed(session, value)?;
    session.hold(weight.bytes)?;
    Ok(weight.bytes)
}

/// Charges a value the evaluation built and hands on: it has to fit the memory budget, and whatever binds it charges it.
fn made(session: &mut SandboxSession, value: Value) -> TemplateResult<Value> {
    let bytes = keep(session, &value)?;
    session.release(bytes);
    Ok(value)
}

/// What a value weighs, its parts spent, one nested past [`MAX_VALUE_DEPTH`] refused.
fn weighed(session: &mut SandboxSession, value: &Value) -> TemplateResult<ValueWeight> {
    let weight = value.weight(session.steps_left().saturating_mul(PARTS_A_STEP));
    session.spend(weight.parts / PARTS_A_STEP)?;
    if weight.depth > MAX_VALUE_DEPTH {
        return Err(TemplateRefusal::NestingTooDeep {
            depth: weight.depth,
            allowed: MAX_VALUE_DEPTH,
        });
    }
    Ok(weight)
}

/// Spends the steps of ordering a list: a walk of it for each round of comparisons.
fn order(session: &mut SandboxSession, list: &Value) -> TemplateResult<()> {
    let weight = weighed(session, list)?;
    let rounds = u64::from(weight.parts.checked_ilog2().unwrap_or(0)).saturating_add(1);
    session.spend(weight.parts.saturating_mul(rounds) / PARTS_A_STEP)?;
    session.read(weight.bytes.saturating_mul(rounds))?;
    Ok(())
}

/// The value `entries` holds under `name`, the look spent.
fn entry<'e>(
    session: &mut SandboxSession,
    entries: &'e [(String, Provenance, Value)],
    name: &str,
) -> TemplateResult<Option<&'e Value>> {
    session.spend(entries.len() as u64 / ENTRIES_A_STEP)?;
    Ok(entries
        .iter()
        .find(|(held, _, _)| held == name)
        .map(|(_, _, value)| value))
}

// ---- tokenizing ----------------------------------------------------------------------------------

const OPENERS: &[(&str, &str, TagKind)] = &[
    ("{{", "}}", TagKind::Output),
    ("{%", "%}", TagKind::Statement),
    ("{#", "#}", TagKind::Comment),
];

fn tokenize(source: &str, session: &mut SandboxSession) -> TemplateResult<Vec<Token>> {
    let mut tokens: Vec<Token> = Vec::new();
    let mut at = 0_usize;
    loop {
        session.step()?;
        let rest = source.get(at..).ok_or(TemplateRefusal::MalformedSource {
            at,
            reason: "stops in the middle of a character",
        })?;
        // the first opener of any kind, so that a source without a comment is not read to its end at every tag
        let found = rest.match_indices('{').find_map(|(offset, _)| {
            let tag = rest.get(offset..)?;
            OPENERS
                .iter()
                .find(|(open, _, _)| tag.starts_with(open))
                .map(|(open, close, kind)| (offset, *open, *close, *kind))
        });
        let Some((offset, open, close, kind)) = found else {
            if !rest.is_empty() {
                tokens.push(Token {
                    kind: TokenKind::Text(rest.to_owned()),
                    at,
                });
            }
            break;
        };
        let leading = rest.get(..offset).ok_or(TemplateRefusal::MalformedSource {
            at,
            reason: "splits a character at a tag boundary",
        })?;
        if !leading.is_empty() {
            tokens.push(Token {
                kind: TokenKind::Text(leading.to_owned()),
                at,
            });
        }
        let tag_at = at.saturating_add(offset);
        let after_open = rest.get(offset.saturating_add(open.len())..).ok_or(
            TemplateRefusal::MalformedSource {
                at: tag_at,
                reason: "opens a tag that the source ends inside of",
            },
        )?;
        let trim_left = after_open.starts_with('-');
        let body_start = if trim_left { 1 } else { 0 };
        let inner = after_open
            .get(body_start..)
            .ok_or(TemplateRefusal::MalformedSource {
                at: tag_at,
                reason: "opens a tag with nothing after it",
            })?;
        let end = tag_end(inner, close, kind).ok_or(TemplateRefusal::MalformedSource {
            at: tag_at,
            reason: "opens a tag the source never closes",
        })?;
        let raw = inner.get(..end).ok_or(TemplateRefusal::MalformedSource {
            at: tag_at,
            reason: "splits a character inside a tag",
        })?;
        let trim_right = raw.ends_with('-');
        let body = if trim_right {
            raw.get(..raw.len().saturating_sub(1))
                .unwrap_or_default()
                .trim()
        } else {
            raw.trim()
        };

        if trim_left {
            trim_previous_text(&mut tokens);
        } else if kind != TagKind::Output {
            // `lstrip_blocks`: a block or comment tag alone on its line after spaces and tabs
            // takes them away
            let line_start = source
                .get(..tag_at)
                .and_then(|before| before.rfind('\n'))
                .map_or(0, |newline| newline.saturating_add(1));
            session.read(tag_at.saturating_sub(line_start) as u64)?;
            let indent = source.get(line_start..tag_at).unwrap_or_default();
            if !indent.is_empty() && indent.chars().all(|c| c == ' ' || c == '\t') {
                strip_previous_indent(&mut tokens, indent.len());
            }
        }

        match kind {
            TagKind::Output => tokens.push(Token {
                kind: TokenKind::Output(body.to_owned()),
                at: tag_at,
            }),
            TagKind::Statement => tokens.push(Token {
                kind: TokenKind::Statement(body.to_owned()),
                at: tag_at,
            }),
            TagKind::Comment => {}
        }

        at = tag_at
            .saturating_add(open.len())
            .saturating_add(body_start)
            .saturating_add(end)
            .saturating_add(close.len());

        if trim_right {
            let rest_after = source.get(at..).unwrap_or_default();
            let trimmed = rest_after.trim_start();
            at = at.saturating_add(rest_after.len().saturating_sub(trimmed.len()));
        } else if kind != TagKind::Output {
            // `trim_blocks`: the first newline after a block or comment tag is not output
            let rest_after = source.get(at..).unwrap_or_default();
            if rest_after.starts_with("\r\n") {
                at = at.saturating_add(2);
            } else if rest_after.starts_with('\n') {
                at = at.saturating_add(1);
            }
        }
    }
    Ok(tokens)
}

/// **Where a tag's `close` stands in `inner`**: as Jinja's lexer reads it, the first `close` outside a quoted text and
/// outside any open `{`, so `{{ {'a': {'b': 1}} }}` ends at its last `}}`. A comment's end is its first `close`.
fn tag_end(inner: &str, close: &str, kind: TagKind) -> Option<usize> {
    if kind == TagKind::Comment {
        return inner.find(close);
    }
    let bytes = inner.as_bytes();
    let (mut depth, mut quote, mut at) = (0_usize, None::<u8>, 0_usize);
    while let Some(&byte) = bytes.get(at) {
        if let Some(open) = quote {
            if byte == b'\\' {
                at = at.saturating_add(1);
            } else if byte == open {
                quote = None;
            }
        } else if depth == 0 && inner.get(at..).is_some_and(|rest| rest.starts_with(close)) {
            return Some(at);
        } else {
            match byte {
                b'\'' | b'"' => quote = Some(byte),
                b'{' => depth = depth.saturating_add(1),
                b'}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        at = at.saturating_add(1);
    }
    None
}

/// Removes the `bytes` of spaces and tabs that end the text token before a block or comment tag
/// standing alone on its line (`lstrip_blocks`).
fn strip_previous_indent(tokens: &mut Vec<Token>, bytes: usize) {
    let Some(last) = tokens.last_mut() else {
        return;
    };
    let TokenKind::Text(text) = &mut last.kind else {
        return;
    };
    let kept = text.len().saturating_sub(bytes);
    text.truncate(kept);
    if text.is_empty() {
        tokens.pop();
    }
}

/// Removes the trailing whitespace of the text token before a `{%-` style tag.
fn trim_previous_text(tokens: &mut Vec<Token>) {
    let Some(last) = tokens.last_mut() else {
        return;
    };
    let TokenKind::Text(text) = &mut last.kind else {
        return;
    };
    let trimmed = text.trim_end().to_owned();
    if trimmed.is_empty() {
        tokens.pop();
    } else {
        *text = trimmed;
    }
}

// ---- lexing an expression ------------------------------------------------------------------------

/// The two-character symbols, tried before the one-character ones so `==` never lexes as two `=`.
const LONG_SYMBOLS: &[&str] = &["==", "!=", "<=", ">="];
const SHORT_SYMBOLS: &[&str] = &[
    "(", ")", "[", "]", "{", "}", ",", ".", "|", "+", "-", "~", ":", "<", ">", "=",
];

/// The escapes a quoted literal may hold. Anything else is a refusal, never the character itself.
const ESCAPES: &[(char, char)] = &[
    ('n', '\n'),
    ('t', '\t'),
    ('r', '\r'),
    ('\\', '\\'),
    ('\'', '\''),
    ('"', '"'),
];

fn lex(text: &str, at: usize) -> TemplateResult<Vec<Lexeme>> {
    let mut lexemes: Vec<Lexeme> = Vec::new();
    let mut rest = text;
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            return Ok(lexemes);
        }
        if lexemes.len() >= MAX_EXPRESSION_LEXEMES {
            return Err(TemplateRefusal::MalformedSource {
                at,
                reason: "writes a longer expression than this subset reads",
            });
        }
        let first = rest
            .chars()
            .next()
            .ok_or(TemplateRefusal::MalformedSource {
                at,
                reason: "writes an expression that ends unexpectedly",
            })?;
        if first == '\'' || first == '"' {
            let (literal, tail) = lex_quoted(rest, first, at)?;
            lexemes.push(Lexeme::Text(literal));
            rest = tail;
            continue;
        }
        if first.is_ascii_digit() {
            let end = rest
                .find(|character: char| !character.is_ascii_digit())
                .unwrap_or(rest.len());
            let digits = rest.get(..end).unwrap_or_default();
            let number = digits
                .parse::<i64>()
                .map_err(|_| TemplateRefusal::MalformedSource {
                    at,
                    reason: "writes an integer this build cannot represent",
                })?;
            lexemes.push(Lexeme::Number(number));
            rest = rest.get(end..).unwrap_or_default();
            continue;
        }
        if first.is_ascii_alphabetic() || first == '_' {
            let end = rest
                .find(|character: char| !(character.is_ascii_alphanumeric() || character == '_'))
                .unwrap_or(rest.len());
            let name = rest.get(..end).unwrap_or_default().to_owned();
            lexemes.push(Lexeme::Name(name));
            rest = rest.get(end..).unwrap_or_default();
            continue;
        }
        let symbol = LONG_SYMBOLS
            .iter()
            .chain(SHORT_SYMBOLS.iter())
            .find(|candidate| rest.starts_with(**candidate));
        match symbol {
            Some(found) => {
                lexemes.push(Lexeme::Symbol(found));
                rest = rest.get(found.len()..).unwrap_or_default();
            }
            None => {
                return Err(TemplateRefusal::MalformedSource {
                    at,
                    reason: why_this_character_is_not_in_the_subset(first),
                });
            }
        }
    }
}

/// Why a character cannot start a lexeme, as precisely as a `&'static str` can say it.
///
/// **The generic answer was true of every construct this subset does not have, which made it
/// useless for the one question an operator actually asks.** A model file's template is not written
/// against this build, so what is wanted is *which Jinja feature this build has not got*.
const fn why_this_character_is_not_in_the_subset(character: char) -> &'static str {
    match character {
        '*' => {
            "writes `*`, and this subset has no multiplication, no power and no argument \
                unpacking"
        }
        '/' => "writes `/`, and this subset has no division",
        '%' => "writes `%`, and this subset has no modulo",
        '!' => "writes `!` outside `!=`, and this subset has no other use for it",
        '&' | '^' => "writes a bitwise operator, which this subset has none of",
        '@' | '$' | '?' | '#' | ';' | '\\' | '`' => {
            "writes a character no construct of this subset uses"
        }
        _ => "writes a character no construct of this subset uses",
    }
}

/// Reads one quoted literal, returning it and what follows.
fn lex_quoted(text: &str, quote: char, at: usize) -> TemplateResult<(String, &str)> {
    let mut literal = String::new();
    let mut characters = text.char_indices();
    // Consume the opening quote.
    characters.next();
    while let Some((index, character)) = characters.next() {
        if character == quote {
            let tail = text
                .get(index.saturating_add(quote.len_utf8())..)
                .unwrap_or_default();
            return Ok((literal, tail));
        }
        if character != '\\' {
            literal.push(character);
            continue;
        }
        // **The escape set is closed.** Real Jinja literals carry `\n` and this template's markers
        // are written with it — `'<|im_start|>system\n'` must be a newline and not two characters —
        // so the escapes below are read. An escape outside the set is a refusal rather than the
        // character after the backslash, because guessing produces a prompt nobody wrote.
        let (_, escaped) = characters.next().ok_or(TemplateRefusal::MalformedSource {
            at,
            reason: "ends inside an escape",
        })?;
        let resolved = ESCAPES
            .iter()
            .find(|(spelling, _)| *spelling == escaped)
            .map(|(_, value)| *value)
            .ok_or(TemplateRefusal::MalformedSource {
                at,
                reason: "writes an escape outside the set this subset reads — \\n, \\t, \\r, \\\\, \
                         \\' and \\\"",
            })?;
        literal.push(resolved);
    }
    Err(TemplateRefusal::MalformedSource {
        at,
        reason: "opens a quoted literal it never closes",
    })
}

// ---- parsing an expression -----------------------------------------------------------------------

/// A cursor over the lexemes of one expression.
struct Parser<'a> {
    lexemes: &'a [Lexeme],
    cursor: usize,
    at: usize,
}

impl<'a> Parser<'a> {
    const fn new(lexemes: &'a [Lexeme], at: usize) -> Self {
        Self {
            lexemes,
            cursor: 0,
            at,
        }
    }

    fn peek(&self) -> Option<&'a Lexeme> {
        self.lexemes.get(self.cursor)
    }

    fn advance(&mut self) -> Option<&'a Lexeme> {
        let lexeme = self.lexemes.get(self.cursor);
        if lexeme.is_some() {
            self.cursor = self.cursor.saturating_add(1);
        }
        lexeme
    }

    fn at_symbol(&self, symbol: &str) -> bool {
        matches!(self.peek(), Some(Lexeme::Symbol(found)) if *found == symbol)
    }

    fn at_keyword(&self, keyword: &str) -> bool {
        matches!(self.peek(), Some(Lexeme::Name(found)) if found == keyword)
    }

    fn take_symbol(&mut self, symbol: &str) -> bool {
        if self.at_symbol(symbol) {
            self.cursor = self.cursor.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn take_keyword(&mut self, keyword: &str) -> bool {
        if self.at_keyword(keyword) {
            self.cursor = self.cursor.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn expect_symbol(&mut self, symbol: &'static str, reason: &'static str) -> TemplateResult<()> {
        if self.take_symbol(symbol) {
            Ok(())
        } else {
            Err(TemplateRefusal::MalformedSource {
                at: self.at,
                reason,
            })
        }
    }

    fn finished(&self) -> bool {
        self.cursor >= self.lexemes.len()
    }

    fn malformed(&self, reason: &'static str) -> TemplateRefusal {
        TemplateRefusal::MalformedSource {
            at: self.at,
            reason,
        }
    }
}

/// Parses one whole expression from a tag body.
fn parse_expression(text: &str, at: usize) -> TemplateResult<Expression> {
    let lexemes = lex(text, at)?;
    parse_expression_from(&lexemes, text, at)
}

fn parse_expression_from(
    lexemes: &[Lexeme],
    spelling: &str,
    at: usize,
) -> TemplateResult<Expression> {
    if lexemes.is_empty() {
        return Err(TemplateRefusal::MalformedSource {
            at,
            reason: "writes an expression with no term",
        });
    }
    let mut parser = Parser::new(lexemes, at);
    let root = parse_conditional(&mut parser, 0)?;
    if !parser.finished() {
        return Err(parser.malformed(
            "writes more after the expression than this subset joins into one — an operator or a \
             construct it has not got",
        ));
    }
    Ok(Expression {
        root,
        spelling: spelling.trim().to_owned(),
    })
}

/// The bound on how deeply one expression may *re-enter* itself.
///
/// **Walking down the precedence ladder is not nesting.** Every expression passes through eleven
/// levels on its way to a term, so counting those would make the bound a bound on the operator set
/// rather than on the source. What is counted is the four places where a sub-expression is parsed
/// from inside another one — a parenthesis, an argument list, a subscript and the `else` of an
/// inline `if` — plus the two unary operators that recurse into themselves. That is what a
/// hand-written `((((…))))` grows, and it is what bounds the evaluator's own recursion afterwards.
fn guard_depth(depth: u32) -> TemplateResult<()> {
    if depth > MAX_EXPRESSION_DEPTH {
        return Err(TemplateRefusal::NestingTooDeep {
            depth,
            allowed: MAX_EXPRESSION_DEPTH,
        });
    }
    Ok(())
}

/// `X if C else Y` — the loosest binding of all, as in Jinja.
fn parse_conditional(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let then = parse_or(parser, depth)?;
    if !parser.take_keyword("if") {
        return Ok(then);
    }
    let condition = parse_or(parser, depth)?;
    let otherwise = if parser.take_keyword("else") {
        Some(Box::new(parse_conditional(
            parser,
            depth.saturating_add(1),
        )?))
    } else {
        None
    };
    Ok(Node::Conditional {
        then: Box::new(then),
        condition: Box::new(condition),
        otherwise,
    })
}

fn parse_or(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let mut left = parse_and(parser, depth)?;
    let mut joined = 1_usize;
    while parser.take_keyword("or") {
        joined = joined.saturating_add(1);
        if joined > MAX_CONCATENATION_OPERANDS {
            return Err(parser.malformed("chains more `or` operands than this subset evaluates"));
        }
        let right = parse_and(parser, depth)?;
        left = Node::Binary {
            op: BinaryOp::Or,
            left: Box::new(left),
            right: Box::new(right),
        };
    }
    Ok(left)
}

fn parse_and(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let mut left = parse_not(parser, depth)?;
    let mut joined = 1_usize;
    while parser.take_keyword("and") {
        joined = joined.saturating_add(1);
        if joined > MAX_CONCATENATION_OPERANDS {
            return Err(parser.malformed("chains more `and` operands than this subset evaluates"));
        }
        let right = parse_not(parser, depth)?;
        left = Node::Binary {
            op: BinaryOp::And,
            left: Box::new(left),
            right: Box::new(right),
        };
    }
    Ok(left)
}

fn parse_not(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    if parser.take_keyword("not") {
        return Ok(Node::Not(Box::new(parse_not(
            parser,
            depth.saturating_add(1),
        )?)));
    }
    parse_comparison(parser, depth)
}

/// One comparison. Chaining is refused rather than given a precedence nobody wrote down.
fn parse_comparison(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let left = parse_additive(parser, depth)?;

    if parser.take_keyword("is") {
        let negated = parser.take_keyword("not");
        let Some(Lexeme::Name(name)) = parser.advance() else {
            return Err(parser.malformed("writes `is` with no test after it"));
        };
        let test = Test::parse(name)?;
        // a test's argument is written in parentheses or bare, as Jinja reads `is sameas false`
        let argument = if !test.takes_argument() {
            None
        } else if parser.take_symbol("(") {
            let argument = parse_conditional(parser, depth.saturating_add(1))?;
            parser.expect_symbol(")", "opens a test's argument and never closes it")?;
            Some(Box::new(argument))
        } else {
            Some(Box::new(parse_postfix(parser, depth.saturating_add(1))?))
        };
        return Ok(Node::Tested {
            base: Box::new(left),
            test,
            negated,
            argument,
        });
    }
    if parser.take_keyword("in") {
        let right = parse_additive(parser, depth)?;
        return Ok(Node::Binary {
            op: BinaryOp::In,
            left: Box::new(left),
            right: Box::new(right),
        });
    }
    if parser.at_keyword("not") {
        // `not in` is one operator; a bare `not` here would be `a not b`, which is nothing.
        let saved = parser.cursor;
        parser.cursor = parser.cursor.saturating_add(1);
        if parser.take_keyword("in") {
            let right = parse_additive(parser, depth)?;
            return Ok(Node::Binary {
                op: BinaryOp::NotIn,
                left: Box::new(left),
                right: Box::new(right),
            });
        }
        parser.cursor = saved;
        return Err(parser.malformed("writes `not` where an operator was expected"));
    }

    for (symbol, op) in [
        ("==", BinaryOp::Equals),
        ("!=", BinaryOp::NotEquals),
        ("<=", BinaryOp::LessOrEqual),
        (">=", BinaryOp::GreaterOrEqual),
        ("<", BinaryOp::Less),
        (">", BinaryOp::Greater),
    ] {
        if parser.take_symbol(symbol) {
            let right = parse_additive(parser, depth)?;
            let node = Node::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
            if parser.at_symbol("==")
                || parser.at_symbol("!=")
                || parser.at_symbol("<")
                || parser.at_symbol(">")
                || parser.at_symbol("<=")
                || parser.at_symbol(">=")
            {
                return Err(parser.malformed(
                    "chains a comparison, which this subset has no precedence \
                                      rule for",
                ));
            }
            return Ok(node);
        }
    }
    Ok(left)
}

fn parse_additive(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let mut left = parse_concat(parser, depth)?;
    let mut joined = 1_usize;
    loop {
        let op = if parser.take_symbol("+") {
            BinaryOp::Add
        } else if parser.take_symbol("-") {
            BinaryOp::Subtract
        } else {
            return Ok(left);
        };
        joined = joined.saturating_add(1);
        if joined > MAX_CONCATENATION_OPERANDS {
            return Err(parser.malformed("joins more operands with `+` than this subset evaluates"));
        }
        let right = parse_concat(parser, depth)?;
        left = Node::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        };
    }
}

fn parse_concat(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let mut left = parse_unary(parser, depth)?;
    let mut joined = 1_usize;
    while parser.take_symbol("~") {
        joined = joined.saturating_add(1);
        if joined > MAX_CONCATENATION_OPERANDS {
            return Err(parser.malformed("joins more operands with `+` than this subset evaluates"));
        }
        let right = parse_unary(parser, depth)?;
        left = Node::Binary {
            op: BinaryOp::Join,
            left: Box::new(left),
            right: Box::new(right),
        };
    }
    Ok(left)
}

fn parse_unary(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    if parser.take_symbol("-") {
        return Ok(Node::Negate(Box::new(parse_unary(
            parser,
            depth.saturating_add(1),
        )?)));
    }
    parse_filtered(parser, depth)
}

fn parse_filtered(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let mut base = parse_postfix(parser, depth)?;
    let mut applied = 0_usize;
    while parser.take_symbol("|") {
        applied = applied.saturating_add(1);
        if applied > MAX_CONCATENATION_OPERANDS {
            return Err(parser.malformed("applies more filters than this subset evaluates"));
        }
        let Some(Lexeme::Name(name)) = parser.advance() else {
            return Err(parser.malformed("writes `|` with no filter name after it"));
        };
        let filter = Filter::parse(name)?;
        let mut arguments = Vec::new();
        let mut keywords: Vec<(String, Node)> = Vec::new();
        if parser.take_symbol("(") {
            for argument in parse_call_arguments(parser, depth.saturating_add(1))? {
                let Some(keyword) = argument.name else {
                    arguments.push(argument.value);
                    continue;
                };
                // a named argument this filter does not read is refused by its name, never ignored
                if !filter.keywords().contains(&keyword.as_str()) {
                    return Err(TemplateRefusal::UnknownFilter {
                        name: format!("{name}({keyword}=…)"),
                    });
                }
                if keywords.iter().any(|(held, _)| *held == keyword) {
                    return Err(parser.malformed("passes a filter one named argument twice"));
                }
                keywords.push((keyword, argument.value));
            }
        }
        // `default(value, true)` also replaces a value that tests false (Jinja's `boolean` argument)
        let (fewest, most) = if matches!(filter, Filter::Map) && !keywords.is_empty() {
            (0, 0)
        } else {
            filter.arity()
        };
        if arguments.len() < fewest || arguments.len() > most {
            return Err(TemplateRefusal::FilterArity {
                name: name.clone(),
                given: arguments.len(),
                expected: if arguments.len() > most { most } else { fewest },
            });
        }
        base = Node::Filtered {
            base: Box::new(base),
            filter,
            name: name.clone(),
            arguments,
            keywords,
        };
    }
    Ok(base)
}

/// The arguments of a filter or a method call, the `(` already consumed.
fn parse_positional_arguments(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Vec<Node>> {
    let mut arguments = Vec::new();
    if parser.take_symbol(")") {
        return Ok(arguments);
    }
    loop {
        if arguments.len() >= MAX_CALL_ARGUMENTS {
            return Err(parser.malformed("passes more arguments than this subset evaluates"));
        }
        arguments.push(parse_conditional(parser, depth.saturating_add(1))?);
        if parser.take_symbol(",") {
            continue;
        }
        parser.expect_symbol(")", "opens an argument list it never closes")?;
        return Ok(arguments);
    }
}

fn parse_postfix(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let mut base = parse_primary(parser, depth)?;
    loop {
        if parser.take_symbol(".") {
            let Some(Lexeme::Name(name)) = parser.advance() else {
                return Err(parser.malformed("writes `.` with no name after it"));
            };
            if parser.take_symbol("(") {
                let method = Method::parse(name)?;
                let arguments = parse_positional_arguments(parser, depth.saturating_add(1))?;
                base = Node::MethodCall {
                    base: Box::new(base),
                    method,
                    arguments,
                };
            } else {
                base = Node::Attribute {
                    base: Box::new(base),
                    name: name.clone(),
                };
            }
            continue;
        }
        if parser.take_symbol("[") {
            base = parse_subscript(parser, base, depth.saturating_add(1))?;
            continue;
        }
        return Ok(base);
    }
}

/// A subscript, the `[` already consumed: `['key']`, `[0]`, or a slice with any part omitted.
fn parse_subscript(parser: &mut Parser<'_>, base: Node, depth: u32) -> TemplateResult<Node> {
    let mut parts: Vec<Option<Node>> = Vec::new();
    let mut current: Option<Node> = None;
    loop {
        if parser.take_symbol("]") {
            parts.push(current);
            break;
        }
        if parser.take_symbol(":") {
            parts.push(current.take());
            if parts.len() > 3 {
                return Err(parser.malformed("writes a slice with more than three parts"));
            }
            continue;
        }
        if current.is_some() {
            return Err(parser.malformed("writes a subscript this subset cannot read"));
        }
        current = Some(parse_conditional(parser, depth.saturating_add(1))?);
    }
    match parts.len() {
        1 => {
            let key = parts
                .into_iter()
                .next()
                .flatten()
                .ok_or_else(|| parser.malformed("subscripts by nothing"))?;
            Ok(Node::Index {
                base: Box::new(base),
                key: Box::new(key),
            })
        }
        2 | 3 => {
            let mut parts = parts.into_iter();
            let start = parts.next().flatten().map(Box::new);
            let stop = parts.next().flatten().map(Box::new);
            let step = parts.next().flatten().map(Box::new);
            Ok(Node::Slice {
                base: Box::new(base),
                start,
                stop,
                step,
            })
        }
        _ => Err(parser.malformed("writes a slice with more than three parts")),
    }
}

fn parse_primary(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Node> {
    guard_depth(depth)?;
    let Some(lexeme) = parser.advance() else {
        return Err(parser.malformed("writes an expression with no term"));
    };
    match lexeme {
        Lexeme::Text(text) => {
            // adjacent literals are one text, as Python and Jinja join them
            let mut joined = text.clone();
            while let Some(Lexeme::Text(next)) = parser.peek() {
                joined.push_str(next);
                parser.advance();
            }
            Ok(Node::Text(joined))
        }
        Lexeme::Number(number) => Ok(Node::Number(*number)),
        Lexeme::Name(name) => match name.as_str() {
            "true" | "True" => Ok(Node::Bool(true)),
            "false" | "False" => Ok(Node::Bool(false)),
            "none" | "None" => Ok(Node::None),
            _ => {
                if parser.take_symbol("(") {
                    let arguments = parse_call_arguments(parser, depth.saturating_add(1))?;
                    Ok(Node::Call {
                        name: name.clone(),
                        arguments,
                    })
                } else {
                    Ok(Node::Name(name.clone()))
                }
            }
        },
        Lexeme::Symbol("(") => {
            // A parenthesised expression, or a tuple. A tuple is only ever read by `in`.
            let mut items = vec![parse_conditional(parser, depth.saturating_add(1))?];
            let mut is_tuple = false;
            while parser.take_symbol(",") {
                is_tuple = true;
                if parser.at_symbol(")") {
                    break;
                }
                if items.len() >= MAX_CALL_ARGUMENTS {
                    return Err(parser.malformed("writes a longer tuple than this subset reads"));
                }
                items.push(parse_conditional(parser, depth.saturating_add(1))?);
            }
            parser.expect_symbol(")", "opens a parenthesis it never closes")?;
            if is_tuple {
                Ok(Node::Tuple(items))
            } else {
                items
                    .into_iter()
                    .next()
                    .ok_or_else(|| parser.malformed("writes an empty parenthesis"))
            }
        }
        Lexeme::Symbol("[") => {
            // A list literal of at most `MAX_CALL_ARGUMENTS` items, the empty one too.
            let mut items = Vec::new();
            while !parser.take_symbol("]") {
                if items.len() >= MAX_CALL_ARGUMENTS {
                    return Err(parser.malformed("writes a longer list than this subset reads"));
                }
                items.push(parse_conditional(parser, depth.saturating_add(1))?);
                if !parser.take_symbol(",") {
                    parser.expect_symbol("]", "opens a list it never closes")?;
                    break;
                }
            }
            Ok(Node::Tuple(items))
        }
        Lexeme::Symbol("{") => {
            // A dictionary literal of at most `MAX_CALL_ARGUMENTS` entries, the empty one too.
            let mut entries = Vec::new();
            while !parser.take_symbol("}") {
                if entries.len() >= MAX_CALL_ARGUMENTS {
                    return Err(
                        parser.malformed("writes a longer dictionary than this subset reads")
                    );
                }
                let key = parse_conditional(parser, depth.saturating_add(1))?;
                parser.expect_symbol(":", "writes a dictionary key with no `:` after it")?;
                let value = parse_conditional(parser, depth.saturating_add(1))?;
                entries.push((key, value));
                if !parser.take_symbol(",") {
                    parser.expect_symbol("}", "opens a dictionary it never closes")?;
                    break;
                }
            }
            Ok(Node::Map(entries))
        }
        Lexeme::Symbol(other) => Err(TemplateRefusal::MalformedSource {
            at: parser.at,
            reason: why_a_symbol_cannot_start_a_term(other),
        }),
    }
}

const fn why_a_symbol_cannot_start_a_term(symbol: &str) -> &'static str {
    match symbol.as_bytes() {
        b"." => "writes `.` where a term was expected",
        b"|" => "writes `|` where a term was expected",
        b"," => "writes a bare comma, and this subset has no tuple outside parentheses",
        b":" => "writes `:` outside a slice or a dictionary",
        b"}" => "writes `}` where a term was expected",
        b"=" => "writes `=` outside a `set` or a keyword argument",
        _ => "writes an operator where a term was expected",
    }
}

/// The arguments of a call, the `(` already consumed. Positional first, then `name=value`.
fn parse_call_arguments(parser: &mut Parser<'_>, depth: u32) -> TemplateResult<Vec<Argument>> {
    let mut arguments: Vec<Argument> = Vec::new();
    if parser.take_symbol(")") {
        return Ok(arguments);
    }
    loop {
        if arguments.len() >= MAX_CALL_ARGUMENTS {
            return Err(parser.malformed("passes more arguments than this subset evaluates"));
        }
        // `name=value` is a keyword argument; anything else is positional. The lookahead is two
        // lexemes and no more, because `a == b` is a comparison and not a binding.
        let keyword = match (
            parser.lexemes.get(parser.cursor),
            parser.lexemes.get(parser.cursor.saturating_add(1)),
        ) {
            (Some(Lexeme::Name(name)), Some(Lexeme::Symbol("="))) => Some(name.clone()),
            _ => None,
        };
        if let Some(name) = &keyword {
            parser.cursor = parser.cursor.saturating_add(2);
            let value = parse_conditional(parser, depth.saturating_add(1))?;
            arguments.push(Argument {
                name: Some(name.clone()),
                value,
            });
        } else {
            let value = parse_conditional(parser, depth.saturating_add(1))?;
            if arguments.iter().any(|argument| argument.name.is_some()) {
                return Err(parser.malformed("writes a positional argument after a named one"));
            }
            arguments.push(Argument { name: None, value });
        }
        if parser.take_symbol(",") {
            continue;
        }
        parser.expect_symbol(")", "opens an argument list it never closes")?;
        return Ok(arguments);
    }
}

// ---- parsing the template ------------------------------------------------------------------------

/// What keyword ends the block being parsed, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockEnd {
    EndFor,
    EndIf,
    EndMacro,
    /// A `{% set name %}` block's body.
    EndSet,
    /// A `{% generation %}` block's body.
    EndGeneration,
    /// An `if` body, which may also end at `elif` or `else`.
    IfArm,
}

impl BlockEnd {
    const fn expected(self) -> &'static str {
        match self {
            Self::EndFor => "`{% endfor %}`",
            Self::EndIf | Self::IfArm => "`{% endif %}`",
            Self::EndMacro => "`{% endmacro %}`",
            Self::EndSet => "`{% endset %}`",
            Self::EndGeneration => "`{% endgeneration %}`",
        }
    }

    fn terminates(self, keyword: &str) -> bool {
        match self {
            Self::EndFor => keyword == "endfor",
            Self::EndIf => keyword == "endif",
            Self::EndMacro => keyword == "endmacro",
            Self::EndSet => keyword == "endset",
            Self::EndGeneration => keyword == "endgeneration",
            Self::IfArm => matches!(keyword, "endif" | "elif" | "else"),
        }
    }
}

fn parse_block(
    tokens: &[Token],
    cursor: &mut usize,
    depth: u32,
    end: Option<BlockEnd>,
    session: &mut SandboxSession,
) -> TemplateResult<Vec<Statement>> {
    if depth > MAX_NESTING_DEPTH {
        return Err(TemplateRefusal::NestingTooDeep {
            depth,
            allowed: MAX_NESTING_DEPTH,
        });
    }
    let mut statements = Vec::new();
    loop {
        session.step()?;
        let Some(token) = tokens.get(*cursor) else {
            return match end {
                Some(kind) => Err(TemplateRefusal::UnbalancedBlock {
                    at: tokens.last().map_or(0, |token| token.at),
                    expected: kind.expected(),
                }),
                None => Ok(statements),
            };
        };
        match &token.kind {
            TokenKind::Text(text) => {
                statements.push(Statement::Text(text.clone()));
                *cursor = cursor.saturating_add(1);
            }
            TokenKind::Output(body) => {
                statements.push(Statement::Output(parse_expression(body, token.at)?));
                *cursor = cursor.saturating_add(1);
            }
            TokenKind::Statement(body) => {
                let keyword = body.split_whitespace().next().unwrap_or_default();
                if let Some(kind) = end
                    && kind.terminates(keyword)
                {
                    return Ok(statements);
                }
                match keyword {
                    "for" => {
                        *cursor = cursor.saturating_add(1);
                        statements.push(parse_for(body, token.at, tokens, cursor, depth, session)?);
                    }
                    "if" => {
                        *cursor = cursor.saturating_add(1);
                        statements.push(parse_if(body, token.at, tokens, cursor, depth, session)?);
                    }
                    "set" => {
                        *cursor = cursor.saturating_add(1);
                        if let Some(name) = set_block_name(body, token.at)? {
                            // `{% set name %}…{% endset %}`: the block's output bound as text
                            let inner = parse_block(
                                tokens,
                                cursor,
                                depth.saturating_add(1),
                                Some(BlockEnd::EndSet),
                                session,
                            )?;
                            expect_keyword(tokens, cursor, "endset", token.at)?;
                            statements.push(Statement::SetBlock { name, body: inner });
                        } else {
                            statements.push(parse_set(body, token.at)?);
                        }
                    }
                    "macro" => {
                        *cursor = cursor.saturating_add(1);
                        statements
                            .push(parse_macro(body, token.at, tokens, cursor, depth, session)?);
                    }
                    "generation" => {
                        if body.split_whitespace().nth(1).is_some() {
                            return Err(TemplateRefusal::MalformedSource {
                                at: token.at,
                                reason: "writes something after `generation`, which takes nothing",
                            });
                        }
                        *cursor = cursor.saturating_add(1);
                        // the body as written: a prompt carries no assistant mask
                        let inner = parse_block(
                            tokens,
                            cursor,
                            depth.saturating_add(1),
                            Some(BlockEnd::EndGeneration),
                            session,
                        )?;
                        expect_keyword(tokens, cursor, "endgeneration", token.at)?;
                        statements.extend(inner);
                    }
                    "endfor" | "endif" | "elif" | "else" | "endmacro" | "endset"
                    | "endgeneration" => {
                        return Err(TemplateRefusal::UnbalancedBlock {
                            at: token.at,
                            expected: "a block opener before it",
                        });
                    }
                    _ => {
                        return Err(TemplateRefusal::MalformedSource {
                            at: token.at,
                            reason: "names a statement this build does not have",
                        });
                    }
                }
            }
        }
    }
}

fn parse_for(
    body: &str,
    at: usize,
    tokens: &[Token],
    cursor: &mut usize,
    depth: u32,
    session: &mut SandboxSession,
) -> TemplateResult<Statement> {
    let lexemes = lex(body, at)?;
    let mut parser = Parser::new(&lexemes, at);
    if !parser.take_keyword("for") {
        return Err(parser.malformed("is not `for <name> in <expression>`"));
    }
    let mut names = Vec::new();
    loop {
        let Some(Lexeme::Name(name)) = parser.advance() else {
            return Err(parser.malformed("is not `for <name> in <expression>`"));
        };
        names.push(name.clone());
        if parser.take_symbol(",") {
            if names.len() >= 2 {
                return Err(parser.malformed(
                    "unpacks more than two names in a `for`, and this subset unpacks a pair",
                ));
            }
            continue;
        }
        break;
    }
    if !parser.take_keyword("in") {
        return Err(parser.malformed("is not `for <name> in <expression>`"));
    }
    let rest = parser.lexemes.get(parser.cursor..).unwrap_or_default();
    if rest.is_empty() {
        return Err(parser.malformed("opens a `for` with nothing to iterate"));
    }
    // A top-level trailing if filters each item. A parenthesized
    // conditional belongs to the iterable. Preserve the existing full
    // conditional form with an explicit else.
    let mut head = Parser::new(rest, at);
    let root = parse_or(&mut head, 0)?;
    let expression = |root| Expression {
        root,
        spelling: body.trim().to_owned(),
    };
    let (iterable, predicate) = if head.take_keyword("if") {
        let condition = parse_or(&mut head, 0)?;
        if head.at_keyword("else") || !names.iter().any(|n| condition.refers_to(n)) {
            (parse_expression_from(rest, body, at)?, None)
        } else if names.len() == 1 && head.finished() {
            (expression(root), Some(expression(condition)))
        } else {
            return Err(
                head.malformed("requires one loop variable and one complete filter condition")
            );
        }
    } else if head.finished() {
        (expression(root), None)
    } else {
        return Err(head.malformed("writes more after the loop iterable"));
    };
    let inner = parse_block(
        tokens,
        cursor,
        depth.saturating_add(1),
        Some(BlockEnd::EndFor),
        session,
    )?;
    expect_keyword(tokens, cursor, "endfor", at)?;
    Ok(Statement::For {
        names,
        iterable,
        predicate,
        body: inner,
    })
}

fn parse_if(
    body: &str,
    at: usize,
    tokens: &[Token],
    cursor: &mut usize,
    depth: u32,
    session: &mut SandboxSession,
) -> TemplateResult<Statement> {
    let mut arms = Vec::new();
    let mut otherwise = None;
    let condition_text = body.strip_prefix("if").unwrap_or_default().trim();
    if condition_text.is_empty() {
        return Err(TemplateRefusal::MalformedSource {
            at,
            reason: "opens an `if` with no condition",
        });
    }
    let mut condition = parse_expression(condition_text, at)?;
    loop {
        session.step()?;
        let arm = parse_block(
            tokens,
            cursor,
            depth.saturating_add(1),
            Some(BlockEnd::IfArm),
            session,
        )?;
        arms.push((condition.clone(), arm));
        let token = tokens
            .get(*cursor)
            .ok_or(TemplateRefusal::UnbalancedBlock {
                at,
                expected: "`{% endif %}`",
            })?;
        let TokenKind::Statement(statement) = &token.kind else {
            return Err(TemplateRefusal::UnbalancedBlock {
                at: token.at,
                expected: "`{% endif %}`",
            });
        };
        let keyword = statement.split_whitespace().next().unwrap_or_default();
        match keyword {
            "endif" => {
                *cursor = cursor.saturating_add(1);
                return Ok(Statement::If { arms, otherwise });
            }
            "elif" => {
                let text = statement.strip_prefix("elif").unwrap_or_default().trim();
                if text.is_empty() {
                    return Err(TemplateRefusal::MalformedSource {
                        at: token.at,
                        reason: "opens an `elif` with no condition",
                    });
                }
                condition = parse_expression(text, token.at)?;
                *cursor = cursor.saturating_add(1);
            }
            "else" => {
                if statement.trim() != "else" {
                    return Err(TemplateRefusal::MalformedSource {
                        at: token.at,
                        reason: "writes `else` with something after it",
                    });
                }
                *cursor = cursor.saturating_add(1);
                let body = parse_block(
                    tokens,
                    cursor,
                    depth.saturating_add(1),
                    Some(BlockEnd::EndIf),
                    session,
                )?;
                expect_keyword(tokens, cursor, "endif", at)?;
                otherwise = Some(body);
                return Ok(Statement::If { arms, otherwise });
            }
            _ => {
                return Err(TemplateRefusal::UnbalancedBlock {
                    at: token.at,
                    expected: "`{% endif %}`",
                });
            }
        }
    }
}

/// The name a `{% set name %}` block binds, or `None` for a `set` that binds an expression.
fn set_block_name(body: &str, at: usize) -> TemplateResult<Option<String>> {
    let lexemes = lex(body, at)?;
    Ok(match lexemes.as_slice() {
        [Lexeme::Name(keyword), Lexeme::Name(name)] if keyword == "set" => Some(name.clone()),
        _ => None,
    })
}

fn parse_set(body: &str, at: usize) -> TemplateResult<Statement> {
    let lexemes = lex(body, at)?;
    let mut parser = Parser::new(&lexemes, at);
    if !parser.take_keyword("set") {
        return Err(parser.malformed("is not a `set` statement"));
    }
    let Some(Lexeme::Name(head)) = parser.advance() else {
        return Err(parser.malformed("is not `set <name> = <expression>`"));
    };
    let target = if parser.take_symbol(".") {
        let Some(Lexeme::Name(attribute)) = parser.advance() else {
            return Err(parser.malformed("is not `set <namespace>.<attribute> = <expression>`"));
        };
        SetTarget::Attribute {
            object: head.clone(),
            attribute: attribute.clone(),
        }
    } else {
        SetTarget::Name(head.clone())
    };
    if !parser.take_symbol("=") {
        return Err(parser.malformed("is not `set <name> = <expression>`"));
    }
    let rest = parser.lexemes.get(parser.cursor..).unwrap_or_default();
    if rest.is_empty() {
        return Err(parser.malformed("binds a name to nothing"));
    }
    Ok(Statement::Set {
        target,
        value: parse_expression_from(rest, body, at)?,
    })
}

fn parse_macro(
    body: &str,
    at: usize,
    tokens: &[Token],
    cursor: &mut usize,
    depth: u32,
    session: &mut SandboxSession,
) -> TemplateResult<Statement> {
    let lexemes = lex(body, at)?;
    let mut parser = Parser::new(&lexemes, at);
    if !parser.take_keyword("macro") {
        return Err(parser.malformed("is not a `macro` statement"));
    }
    let Some(Lexeme::Name(name)) = parser.advance() else {
        return Err(parser.malformed("is not `macro <name>(<parameters>)`"));
    };
    let name = name.clone();
    parser.expect_symbol("(", "is not `macro <name>(<parameters>)`")?;
    let mut parameters: Vec<(String, Option<Expression>)> = Vec::new();
    if !parser.take_symbol(")") {
        loop {
            if parameters.len() >= MAX_CALL_ARGUMENTS {
                return Err(parser.malformed("declares more parameters than this subset binds"));
            }
            let Some(Lexeme::Name(parameter)) = parser.advance() else {
                return Err(parser.malformed("declares a macro parameter that is not a name"));
            };
            let parameter = parameter.clone();
            let default = if parser.take_symbol("=") {
                let start = parser.cursor;
                let node = parse_conditional(&mut parser, 0)?;
                let spelling = format!("the default of `{parameter}`");
                let _ = start;
                Some(Expression {
                    root: node,
                    spelling,
                })
            } else {
                None
            };
            parameters.push((parameter, default));
            if parser.take_symbol(",") {
                continue;
            }
            parser.expect_symbol(")", "opens a parameter list it never closes")?;
            break;
        }
    }
    if !parser.finished() {
        return Err(parser.malformed("writes something after a macro's parameter list"));
    }
    let inner = parse_block(
        tokens,
        cursor,
        depth.saturating_add(1),
        Some(BlockEnd::EndMacro),
        session,
    )?;
    expect_keyword(tokens, cursor, "endmacro", at)?;
    Ok(Statement::Macro(MacroDefinition {
        name,
        parameters,
        body: Rc::new(inner),
    }))
}

fn expect_keyword(
    tokens: &[Token],
    cursor: &mut usize,
    keyword: &'static str,
    at: usize,
) -> TemplateResult<()> {
    let expected = match keyword {
        "endfor" => "`{% endfor %}`",
        "endmacro" => "`{% endmacro %}`",
        "endset" => "`{% endset %}`",
        _ => "`{% endif %}`",
    };
    let token = tokens
        .get(*cursor)
        .ok_or(TemplateRefusal::UnbalancedBlock { at, expected })?;
    let TokenKind::Statement(statement) = &token.kind else {
        return Err(TemplateRefusal::UnbalancedBlock {
            at: token.at,
            expected,
        });
    };
    if statement.trim() != keyword {
        return Err(TemplateRefusal::UnbalancedBlock {
            at: token.at,
            expected,
        });
    }
    *cursor = cursor.saturating_add(1);
    Ok(())
}

// ---- evaluating -----------------------------------------------------------------------------------

/// One lexical scope.
#[derive(Default)]
struct LexicalScope {
    /// The names bound in it, the latest binding last.
    names: Vec<(String, Value)>,
    /// The bytes charged for them, released when the scope ends.
    held: u64,
    /// The loop turn it is the scope of.
    turn: Option<LoopTurn>,
}

/// A loop's turn: what `loop` answers in its body.
struct LoopTurn {
    index: usize,
    items: Rc<Vec<Value>>,
}

impl LoopTurn {
    /// `loop`, built where a template asks for it.
    fn value(&self) -> Value {
        let (index, length) = (self.index, self.items.len());
        let previtem = index
            .checked_sub(1)
            .and_then(|before| self.items.get(before))
            .cloned()
            .unwrap_or(Value::Unset("the first iteration has no previous item"));
        let nextitem = self
            .items
            .get(index.saturating_add(1))
            .cloned()
            .unwrap_or(Value::Unset("the last iteration has no next item"));
        Value::template_map(vec![
            ("index0".to_owned(), Value::Number(index as i64)),
            (
                "index".to_owned(),
                Value::Number((index as i64).saturating_add(1)),
            ),
            ("first".to_owned(), Value::Bool(index == 0)),
            (
                "last".to_owned(),
                Value::Bool(index.saturating_add(1) == length),
            ),
            ("length".to_owned(), Value::Number(length as i64)),
            ("previtem".to_owned(), previtem),
            ("nextitem".to_owned(), nextitem),
        ])
    }

    /// The bytes of the two items beside this turn's that [`Self::value`] copies.
    fn beside(&self) -> u64 {
        let text = |item: Option<&Value>| item.map_or(0, Value::text_size);
        text(
            self.index
                .checked_sub(1)
                .and_then(|before| self.items.get(before)),
        )
        .saturating_add(text(self.items.get(self.index.saturating_add(1))))
    }
}

/// The evaluation's mutable state.
///
/// One struct rather than eight arguments, because the namespace store, the macro table and the
/// capture stack all outlive the block being executed and all have to be reachable from an
/// expression.
struct Machine<'a> {
    session: &'a mut SandboxSession,
    /// Lexical scopes, innermost last. Frame 0 is the template's module scope.
    scopes: Vec<LexicalScope>,
    macros: Vec<MacroDefinition>,
    /// The store [`Value::Namespace`] indexes into.
    namespaces: Vec<Vec<(String, Value)>>,
    /// Output redirection, innermost last. Non-empty exactly while a macro body is running. Each
    /// buffer carries the provenance of what was captured into it.
    capture: Vec<(String, Provenance)>,
    call_depth: u32,
    /// The client ranges of the session's output, as absolute offsets into it.
    content: Provenance,
}

impl Machine<'_> {
    /// Writes text to wherever output is going: the session, or the innermost capture buffer.
    ///
    /// A captured byte is charged to [`SandboxSession::hold`] rather than to the output budget,
    /// because it may never reach the output — `{% set x = macro() %}` keeps it as a value. It is
    /// released when the capture ends. So a macro that emits without bound meets the memory budget
    /// instead of the output one, and both are declared before the template is read.
    ///
    /// `provenance` is the client ranges of `text`; they are recorded at the offset the text lands
    /// at, so what the session finally holds can be split into the template's text and content.
    fn emit(&mut self, text: &str, provenance: &Provenance) -> TemplateResult<()> {
        if self.capture.is_empty() {
            let offset = self.session.output().len();
            self.session.emit(text)?;
            self.content.append(provenance, offset);
            return Ok(());
        }
        self.session
            .hold((text.len() as u64).saturating_add(provenance.byte_size()))?;
        if let Some((buffer, captured)) = self.capture.last_mut() {
            captured.append(provenance, buffer.len());
            buffer.push_str(text);
        }
        Ok(())
    }

    fn execute(&mut self, statements: &[Statement], depth: u32) -> TemplateResult<()> {
        if depth > MAX_NESTING_DEPTH {
            return Err(TemplateRefusal::NestingTooDeep {
                depth,
                allowed: MAX_NESTING_DEPTH,
            });
        }
        for statement in statements {
            self.session.step()?;
            match statement {
                Statement::Text(text) => self.emit(text, &Provenance::none())?,
                Statement::Output(expression) => {
                    let value = self.eval(&expression.root, &expression.spelling)?;
                    let (text, provenance) = value.render_text(&expression.spelling)?;
                    self.emit(&text, &provenance)?;
                }
                Statement::Set { target, value } => self.execute_set(target, value)?,
                Statement::SetBlock { name, body } => {
                    // captured as a macro's output is, then bound where a `set` binds
                    self.capture.push((String::new(), Provenance::none()));
                    let outcome = self.execute(body, depth.saturating_add(1));
                    let (captured, provenance) = self.capture.pop().unwrap_or_default();
                    outcome?;
                    // the capture's bytes stay charged, now to the scope
                    let captured = Value::Text(captured, provenance);
                    let bytes = captured.text_size();
                    self.bind(name, captured, bytes)?;
                }
                Statement::Macro(definition) => {
                    if self.macros.len() >= MAX_MACROS {
                        return Err(TemplateRefusal::MalformedSource {
                            at: 0,
                            reason: "defines more macros than this subset holds",
                        });
                    }
                    // A redefinition replaces, which is Jinja: the later definition is the one a
                    // call after it reaches.
                    if let Some(existing) = self
                        .macros
                        .iter_mut()
                        .find(|held| held.name == definition.name)
                    {
                        *existing = definition.clone();
                    } else {
                        self.macros.push(definition.clone());
                    }
                }
                Statement::If { arms, otherwise } => {
                    let mut taken = false;
                    for (condition, body) in arms {
                        self.session.step()?;
                        let value = self.eval(&condition.root, &condition.spelling)?;
                        if value.is_truthy() {
                            self.execute(body, depth.saturating_add(1))?;
                            taken = true;
                            break;
                        }
                    }
                    if !taken && let Some(body) = otherwise {
                        self.execute(body, depth.saturating_add(1))?;
                    }
                }
                Statement::For {
                    names,
                    iterable,
                    predicate,
                    body,
                } => self.execute_for(names, iterable, predicate.as_ref(), body, depth)?,
            }
        }
        Ok(())
    }

    /// Binds a name in the innermost scope, `bytes` already charged for it.
    fn bind(&mut self, name: &str, value: Value, bytes: u64) -> TemplateResult<()> {
        let scope = self
            .scopes
            .last_mut()
            .ok_or(TemplateRefusal::MalformedSource {
                at: 0,
                reason: "binds a name with no scope to bind it in",
            })?;
        scope.names.push((name.to_owned(), value));
        scope.held = scope.held.saturating_add(bytes);
        Ok(())
    }

    /// Ends the innermost scope and gives back what its names held.
    fn end_scope(&mut self) {
        if let Some(scope) = self.scopes.pop() {
            self.session.release(scope.held);
        }
    }

    fn execute_set(&mut self, target: &SetTarget, value: &Expression) -> TemplateResult<()> {
        let evaluated = self.eval(&value.root, &value.spelling)?;
        let bytes = keep(self.session, &evaluated)?;
        match target {
            SetTarget::Name(name) => self.bind(name, evaluated, bytes),
            SetTarget::Attribute { object, attribute } => {
                let holder = self.lookup(object, &value.spelling)?;
                let Value::Namespace(index) = holder else {
                    return Err(TemplateRefusal::TypeMismatch {
                        path: object.clone(),
                        expected: "a namespace, which is the only thing an attribute is assigned on",
                        found: holder.kind(),
                    });
                };
                let entries =
                    self.namespaces
                        .get_mut(index)
                        .ok_or(TemplateRefusal::MalformedSource {
                            at: 0,
                            reason: "assigns to a namespace that no longer exists",
                        })?;
                // the value replaced is given back: a loop that grows one attribute (`ns.list = ns.list + [x]`) holds
                // its latest value, not every value it has had
                let replaced = match entries.iter_mut().find(|(key, _)| key == attribute) {
                    Some((_, held)) => std::mem::replace(held, evaluated).byte_size(),
                    None => {
                        entries.push((attribute.clone(), evaluated));
                        0
                    }
                };
                self.session.release(replaced);
                Ok(())
            }
        }
    }

    fn execute_for(
        &mut self,
        names: &[String],
        iterable: &Expression,
        predicate: Option<&Expression>,
        body: &[Statement],
        depth: u32,
    ) -> TemplateResult<()> {
        let value = self.eval(&iterable.root, &iterable.spelling)?;
        // An unsupplied optional name is not "not a list": it is a capability this build has not
        // got, and the refusal has to say which one.
        let value = value.used(&iterable.spelling)?.clone();
        // **A map iterates its keys, in the map's own order**, as Jinja2 does for a dict and llama.cpp's engine for
        // an object (Qwen3.5 0.8B's declared template walks a tool call's arguments this way, `for name in
        // tool_call.arguments`, and a chat with a tool call in its history was refused before any prompt existed).
        // Each key is text carrying the key's own provenance: a key of request data stays the client's, as `items`
        // and `tojson` keep it. Unpacking two names over a map's keys is still refused below (a key is no pair).
        let value = match value {
            Value::Map(entries) => Value::list(
                entries
                    .iter()
                    .map(|(key, provenance, _)| Value::Text(key.clone(), provenance.clone()))
                    .collect(),
            ),
            other => other,
        };
        // the list stays alive as long as the loop does, and every turn's items are its own
        let listed = keep(self.session, &value)?;
        let Value::List(items) = value else {
            return Err(TemplateRefusal::TypeMismatch {
                path: iterable.spelling.clone(),
                expected: "a list or a map, which `for` needs",
                found: value.kind(),
            });
        };
        let items = if let (Some(cond), [name]) = (predicate, names) {
            let mut kept = Vec::new();
            for item in items.iter() {
                self.session.step()?;
                self.session.copy(item.text_size())?;
                self.scopes.push(LexicalScope {
                    names: vec![(name.clone(), item.clone())],
                    ..LexicalScope::default()
                });
                let result = self.eval(&cond.root, &cond.spelling);
                self.end_scope();
                if result?.is_truthy() {
                    kept.push(item.clone());
                }
            }
            Rc::new(kept)
        } else {
            items
        };
        for (index, item) in items.iter().enumerate() {
            self.session.step()?;
            let bound = match names {
                [single] => vec![(single.clone(), item.clone())],
                [first, second] => {
                    let Value::List(pair) = item else {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: iterable.spelling.clone(),
                            expected: "a list of pairs, which unpacking two names needs",
                            found: item.kind(),
                        });
                    };
                    let (Some(key), Some(held), 2) = (pair.first(), pair.get(1), pair.len()) else {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: iterable.spelling.clone(),
                            expected: "a pair, which unpacking two names needs",
                            found: "a list of another length",
                        });
                    };
                    vec![(first.clone(), key.clone()), (second.clone(), held.clone())]
                }
                _ => {
                    return Err(TemplateRefusal::MalformedSource {
                        at: 0,
                        reason: "unpacks a number of names this subset does not bind",
                    });
                }
            };
            // the texts of a turn are copies; a list or a map in it is the loop's own, charged above
            let held = bound
                .iter()
                .map(|(_, value)| value.text_size())
                .fold(0_u64, u64::saturating_add);
            self.session.hold(held)?;
            self.scopes.push(LexicalScope {
                names: bound,
                held,
                turn: Some(LoopTurn {
                    index,
                    items: Rc::clone(&items),
                }),
            });
            let outcome = self.execute(body, depth.saturating_add(1));
            self.end_scope();
            outcome?;
        }
        self.session.release(listed);
        Ok(())
    }

    /// The value one name holds, searching the innermost scope outwards.
    fn lookup(&mut self, name: &str, spelling: &str) -> TemplateResult<Value> {
        for scope in self.scopes.iter().rev() {
            self.session
                .spend(scope.names.len() as u64 / ENTRIES_A_STEP)?;
            if let Some((_, value)) = scope.names.iter().rev().find(|(held, _)| held == name) {
                return Ok(value.clone());
            }
            if let (Some(turn), "loop") = (&scope.turn, name) {
                self.session.copy(turn.beside())?;
                return Ok(turn.value());
            }
        }
        // **The rule that did not move.** A name the environment does not hold is a refusal, and
        // `is defined` cannot rescue it: that question is about names the environment declared.
        let _ = spelling;
        Err(TemplateRefusal::UnknownVariable {
            path: name.to_owned(),
        })
    }

    /// One node's value, its step spent and the text it answers, which is a copy. A list and a map are shared, and
    /// spent where they are built or walked.
    fn eval(&mut self, node: &Node, spelling: &str) -> TemplateResult<Value> {
        self.session.step()?;
        let value = self.eval_node(node, spelling)?;
        self.session.copy(value.text_size())?;
        Ok(value)
    }

    fn eval_node(&mut self, node: &Node, spelling: &str) -> TemplateResult<Value> {
        match node {
            Node::Text(text) => Ok(Value::Text(text.clone(), Provenance::none())),
            Node::Number(number) => Ok(Value::Number(*number)),
            Node::Bool(flag) => Ok(Value::Bool(*flag)),
            Node::None => Ok(Value::None),
            Node::Name(name) => self.lookup(name, spelling),
            Node::Tuple(items) => {
                let mut values = Vec::with_capacity(items.len());
                for item in items {
                    values.push(self.eval(item, spelling)?);
                }
                Ok(Value::list(values))
            }
            Node::Map(written) => {
                let mut entries: Vec<(String, Provenance, Value)> =
                    Vec::with_capacity(written.len());
                for (key, value) in written {
                    let key = self.eval(key, spelling)?;
                    let Value::Text(key, provenance) = key.used(spelling)?.clone() else {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: spelling.to_owned(),
                            expected: "a dictionary key of text",
                            found: key.kind(),
                        });
                    };
                    let value = self.eval(value, spelling)?;
                    match entries.iter_mut().find(|(held, _, _)| *held == key) {
                        Some(entry) => entry.2 = value,
                        None => entries.push((key, provenance, value)),
                    }
                }
                Ok(Value::map(entries))
            }
            Node::Attribute { base, name } => {
                let value = self.eval(base, spelling)?;
                self.attribute(&value, name, spelling)
            }
            Node::Index { base, key } => {
                let value = self.eval(base, spelling)?;
                let key = self.eval(key, spelling)?;
                index_value(
                    self.session,
                    value.used(spelling)?,
                    key.used(spelling)?,
                    spelling,
                )
            }
            Node::Slice {
                base,
                start,
                stop,
                step,
            } => {
                let value = self.eval(base, spelling)?;
                let start = self.eval_optional_index(start.as_deref(), spelling)?;
                let stop = self.eval_optional_index(stop.as_deref(), spelling)?;
                let step = self.eval_optional_index(step.as_deref(), spelling)?;
                let sliced = slice_value(
                    self.session,
                    value.used(spelling)?,
                    start,
                    stop,
                    step,
                    spelling,
                )?;
                made(self.session, sliced)
            }
            Node::Filtered {
                base,
                filter,
                name,
                arguments,
                keywords,
            } => {
                let value = self.eval(base, spelling)?;
                let mut evaluated = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    evaluated.push(self.eval(argument, spelling)?);
                }
                let mut named = Vec::with_capacity(keywords.len());
                for (keyword, argument) in keywords {
                    named.push((keyword.clone(), self.eval(argument, spelling)?));
                }
                let _ = name;
                self.apply_filter(*filter, value, &evaluated, &named, spelling)
            }
            Node::Call { name, arguments } => self.call(name, arguments, spelling),
            Node::MethodCall {
                base,
                method,
                arguments,
            } => {
                let value = self.eval(base, spelling)?;
                let mut evaluated = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    evaluated.push(self.eval(argument, spelling)?);
                }
                let answer = apply_method(
                    self.session,
                    *method,
                    value.used(spelling)?,
                    &evaluated,
                    spelling,
                )?;
                // the pairs `items()` builds and the pieces `split` cuts are values this call made
                if matches!(method, Method::Items | Method::Split) {
                    return made(self.session, answer);
                }
                Ok(answer)
            }
            Node::Negate(inner) => {
                let value = self.eval(inner, spelling)?;
                match value.used(spelling)? {
                    Value::Number(number) => number.checked_neg().map(Value::Number).ok_or(
                        TemplateRefusal::ArithmeticOverflow {
                            operator: "unary `-`",
                        },
                    ),
                    other => Err(TemplateRefusal::TypeMismatch {
                        path: spelling.to_owned(),
                        expected: "a number, which `-` negates",
                        found: other.kind(),
                    }),
                }
            }
            Node::Not(inner) => {
                let value = self.eval(inner, spelling)?;
                Ok(Value::Bool(!value.is_truthy()))
            }
            Node::Tested {
                base,
                test,
                negated,
                argument,
            } => {
                let value = self.eval(base, spelling)?;
                // the argument is a value like any other: an unsupplied one is refused by name, and `sameas` compares
                // only against the singletons whose identity is their value
                let argument = match argument {
                    Some(node) => {
                        let held = self.eval(node, spelling)?.used(spelling)?.clone();
                        if !matches!(held, Value::Bool(_) | Value::None) {
                            return Err(TemplateRefusal::TypeMismatch {
                                path: spelling.to_owned(),
                                expected: "true, false or none, the values `sameas` compares by identity",
                                found: held.kind(),
                            });
                        }
                        Some(held)
                    }
                    None => None,
                };
                // A test is the only thing an unsupplied optional name may be asked, because it is
                // the only thing that yields a decision rather than text. `Test::holds` answers it
                // the way real Jinja answers it about an undefined name.
                let holds = test.holds(&value, argument.as_ref());
                Ok(Value::Bool(holds != *negated))
            }
            Node::Conditional {
                then,
                condition,
                otherwise,
            } => {
                let taken = self.eval(condition, spelling)?.is_truthy();
                if taken {
                    return self.eval(then, spelling);
                }
                match otherwise {
                    Some(branch) => self.eval(branch, spelling),
                    // Jinja's undefined: `{{ }}` writes nothing for it, a test, a truth test and `default` may ask about
                    // it, and any other use is refused by name (Gemma 4's template writes a comma this way)
                    None => Ok(Value::Unset(NO_ELSE)),
                }
            }
            Node::Binary { op, left, right } => self.eval_binary(*op, left, right, spelling),
        }
    }

    fn eval_optional_index(
        &mut self,
        node: Option<&Node>,
        spelling: &str,
    ) -> TemplateResult<Option<i64>> {
        let Some(node) = node else {
            return Ok(None);
        };
        let value = self.eval(node, spelling)?;
        match value.used(spelling)? {
            Value::Number(number) => Ok(Some(*number)),
            other => Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a number, which a slice bound needs",
                found: other.kind(),
            }),
        }
    }

    fn eval_binary(
        &mut self,
        op: BinaryOp,
        left: &Node,
        right: &Node,
        spelling: &str,
    ) -> TemplateResult<Value> {
        // `and` and `or` short-circuit, which is what lets `loop.previtem and loop.previtem.role`
        // be written at all: on the first iteration the left side is unsupplied and the right side
        // is never evaluated.
        // Each answers the operand that decided it, as Python and Jinja do (`name or 'unknown'` is a text), so a
        // condition reads the same truth it always did.
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            let first = self.eval(left, spelling)?;
            return match (op, first.is_truthy()) {
                (BinaryOp::And, false) | (BinaryOp::Or, true) => Ok(first),
                _ => self.eval(right, spelling),
            };
        }
        let left = self.eval(left, spelling)?;
        let right = self.eval(right, spelling)?;
        if matches!(op, BinaryOp::Equals | BinaryOp::NotEquals)
            && (left.is_undefined() || right.is_undefined())
        {
            let same = left.is_undefined() && right.is_undefined();
            return Ok(Value::Bool(same == (op == BinaryOp::Equals)));
        }
        // `~` writes both sides as text, and an undefined one writes nothing
        if op != BinaryOp::Join || !left.is_undefined() {
            left.used(spelling)?;
        }
        if op != BinaryOp::Join || !right.is_undefined() {
            right.used(spelling)?;
        }
        let (left, right) = (&left, &right);
        match op {
            BinaryOp::And | BinaryOp::Or => unreachable_binary(spelling),
            BinaryOp::Add => match (left, right) {
                (Value::Text(first, first_from), Value::Text(second, second_from)) => {
                    let bytes = (first.len() as u64).saturating_add(second.len() as u64);
                    self.session.hold(bytes)?;
                    let mut joined =
                        String::with_capacity(first.len().saturating_add(second.len()));
                    joined.push_str(first);
                    joined.push_str(second);
                    let mut provenance = first_from.clone();
                    provenance.append(second_from, first.len());
                    self.session.release(bytes);
                    Ok(Value::Text(joined, provenance))
                }
                (Value::Number(first), Value::Number(second)) => first
                    .checked_add(*second)
                    .map(Value::Number)
                    .ok_or(TemplateRefusal::ArithmeticOverflow { operator: "`+`" }),
                (Value::List(first), Value::List(second)) => {
                    // the first list's items, then the second's, as Python joins two lists
                    // held while it is built and released, as the text join is: a `set` charges what it binds
                    let bytes =
                        keep(self.session, left)?.saturating_add(keep(self.session, right)?);
                    let items = (first.len() as u64).saturating_add(second.len() as u64);
                    self.session.spend(items / PARTS_A_STEP)?;
                    let joined = Value::list(first.iter().chain(second.iter()).cloned().collect());
                    self.session.release(bytes);
                    Ok(joined)
                }
                (first, second) => Err(TemplateRefusal::TypeMismatch {
                    path: spelling.to_owned(),
                    expected: "two texts, two numbers or two lists, which is what `+` joins and adds",
                    found: if matches!(first, Value::Text(..) | Value::Number(_)) {
                        second.kind()
                    } else {
                        first.kind()
                    },
                }),
            },
            BinaryOp::Subtract => match (left, right) {
                (Value::Number(first), Value::Number(second)) => first
                    .checked_sub(*second)
                    .map(Value::Number)
                    .ok_or(TemplateRefusal::ArithmeticOverflow { operator: "`-`" }),
                (first, second) => Err(TemplateRefusal::TypeMismatch {
                    path: spelling.to_owned(),
                    expected: "two numbers, which is what `-` subtracts",
                    found: if matches!(first, Value::Number(_)) {
                        second.kind()
                    } else {
                        first.kind()
                    },
                }),
            },
            BinaryOp::Join => {
                let (first, first_from) = left.render_text(spelling)?;
                let (second, second_from) = right.render_text(spelling)?;
                let bytes = (first.len() as u64).saturating_add(second.len() as u64);
                self.session.hold(bytes)?;
                let mut joined = String::with_capacity(first.len().saturating_add(second.len()));
                joined.push_str(&first);
                joined.push_str(&second);
                let mut provenance = first_from;
                provenance.append(&second_from, first.len());
                self.session.release(bytes);
                Ok(Value::Text(joined, provenance))
            }
            BinaryOp::Equals | BinaryOp::NotEquals => {
                // two texts were spent where they were answered; two lists or two maps are walked here
                if matches!(
                    (left, right),
                    (Value::List(_), Value::List(_)) | (Value::Map(_), Value::Map(_))
                ) {
                    walk(self.session, left)?;
                }
                Ok(Value::Bool(left.same(right) == (op == BinaryOp::Equals)))
            }
            BinaryOp::Less
            | BinaryOp::Greater
            | BinaryOp::LessOrEqual
            | BinaryOp::GreaterOrEqual => {
                let ordering = match (left, right) {
                    (Value::Number(first), Value::Number(second)) => first.cmp(second),
                    (Value::Text(first, _), Value::Text(second, _)) => first.cmp(second),
                    (first, second) => {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: spelling.to_owned(),
                            expected: "two numbers or two texts, which is what this subset orders",
                            found: if matches!(first, Value::Number(_) | Value::Text(..)) {
                                second.kind()
                            } else {
                                first.kind()
                            },
                        });
                    }
                };
                Ok(Value::Bool(match op {
                    BinaryOp::Less => ordering.is_lt(),
                    BinaryOp::Greater => ordering.is_gt(),
                    BinaryOp::LessOrEqual => ordering.is_le(),
                    _ => ordering.is_ge(),
                }))
            }
            BinaryOp::In => Ok(Value::Bool(contains(self.session, right, left, spelling)?)),
            BinaryOp::NotIn => Ok(Value::Bool(!contains(self.session, right, left, spelling)?)),
        }
    }

    fn attribute(&mut self, value: &Value, name: &str, spelling: &str) -> TemplateResult<Value> {
        self.session.step()?;
        match value.used(spelling)? {
            // **a key a map lacks is unsupplied**, as its subscript is (`index_value`) and as Jinja's `a.b` answers:
            // Muse Glimmer's template asks `tool.type is defined` of every tool
            Value::Map(entries) => Ok(entry(self.session, entries, name)?
                .cloned()
                .unwrap_or(Value::Unset(MISSING_KEY))),
            Value::Namespace(index) => {
                let entries =
                    self.namespaces
                        .get(*index)
                        .ok_or(TemplateRefusal::MalformedSource {
                            at: 0,
                            reason: "reads a namespace that no longer exists",
                        })?;
                entries
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, held)| held.clone())
                    .ok_or_else(|| TemplateRefusal::UnknownVariable {
                        path: format!("{spelling} — the namespace attribute `{name}`"),
                    })
            }
            scalar if scalar.is_scalar() => Ok(Value::Unset(NO_KEYS)),
            other => Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a map or a namespace, which a dotted path needs",
                found: other.kind(),
            }),
        }
    }

    fn apply_filter(
        &mut self,
        filter: Filter,
        value: Value,
        arguments: &[Value],
        keywords: &[(String, Value)],
        spelling: &str,
    ) -> TemplateResult<Value> {
        self.session.step()?;
        // `default` is the third and last construct that may see an unsupplied optional name, and
        // it is the one that consumes it. Every other filter reads the value.
        if filter == Filter::Default {
            let replacement = arguments
                .first()
                .ok_or(TemplateRefusal::FilterArity {
                    name: "default".to_owned(),
                    given: 0,
                    expected: 1,
                })?
                .clone();
            let falsy_too = matches!(arguments.get(1), Some(Value::Bool(true)));
            return Ok(match value {
                Value::Unset(_) => replacement,
                held if falsy_too && !held.is_truthy() => replacement,
                held => held,
            });
        }
        // a text filter reads what the client's data lacks as the empty text, as Jinja's undefined writes itself
        let reads_text = matches!(
            filter,
            Filter::String | Filter::Trim | Filter::Upper | Filter::Lower
        );
        if !(reads_text && value.is_undefined()) {
            value.used(spelling)?;
        }
        self.session.read(value.text_size())?;
        match (filter, value) {
            (Filter::Safe, held) => Ok(held),
            (Filter::List, Value::List(items)) => Ok(Value::List(items)),
            (Filter::Sort, Value::List(items)) => {
                order(self.session, &Value::List(Rc::clone(&items)))?;
                let attribute = match keyword(keywords, "attribute", spelling)? {
                    None => None,
                    Some(Value::Text(name, _)) => Some(name.as_str()),
                    Some(other) => {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: spelling.to_owned(),
                            expected: "the name of the key `sort` orders by",
                            found: other.kind(),
                        });
                    }
                };
                let case_sensitive = case_sensitive(keywords, spelling)?;
                let mut keyed = Vec::with_capacity(items.len());
                for item in Rc::unwrap_or_clone(items) {
                    let key = match (attribute, &item) {
                        (None, held) => held,
                        (Some(name), Value::Map(entries)) => entries
                            .iter()
                            .find(|(key, _, _)| key == name)
                            .map(|(_, _, held)| held)
                            .ok_or_else(|| TemplateRefusal::TypeMismatch {
                                path: spelling.to_owned(),
                                expected: "a map holding the key `sort` orders by",
                                found: "a map without it",
                            })?,
                        (Some(_), other) => {
                            return Err(TemplateRefusal::TypeMismatch {
                                path: spelling.to_owned(),
                                expected: "a map, which `sort(attribute=…)` reads",
                                found: other.kind(),
                            });
                        }
                    };
                    let key = match key {
                        Value::Number(number) => SortKey::Number(*number),
                        Value::Bool(flag) => SortKey::Number(i64::from(*flag)),
                        // Rust orders UTF-8 bytes as Python orders code points
                        Value::Text(text, _) if case_sensitive => SortKey::Text(text.clone()),
                        Value::Text(text, _) => SortKey::Text(text.to_lowercase()),
                        other => {
                            return Err(TemplateRefusal::TypeMismatch {
                                path: spelling.to_owned(),
                                expected: "text or a number, which `sort` orders",
                                found: other.kind(),
                            });
                        }
                    };
                    keyed.push((key, item));
                }
                let numbers = keyed
                    .iter()
                    .filter(|(key, _)| matches!(key, SortKey::Number(_)))
                    .count();
                if numbers != 0 && numbers != keyed.len() {
                    return Err(TemplateRefusal::TypeMismatch {
                        path: spelling.to_owned(),
                        expected: "keys all text or all numbers, which `sort` compares",
                        found: "text beside a number",
                    });
                }
                // stable, as Python's sort
                keyed.sort_by(|(first, _), (second, _)| first.cmp(second));
                let sorted = Value::list(keyed.into_iter().map(|(_, item)| item).collect());
                made(self.session, sorted)
            }
            (Filter::DictSort, held @ Value::Map(_)) => {
                order(self.session, &held)?;
                let mut keyed: Vec<(String, Value)> = pairs_of(held)
                    .into_iter()
                    .map(|pair| (first_text(&pair).to_lowercase(), pair))
                    .collect();
                keyed.sort_by(|(first, _), (second, _)| first.cmp(second));
                let pairs = Value::list(keyed.into_iter().map(|(_, pair)| pair).collect());
                made(self.session, pairs)
            }
            (Filter::Map, Value::List(items)) => {
                if let Some(key) = keyword(keywords, "attribute", spelling)? {
                    let Value::Text(name, _) = key else {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: spelling.into(),
                            expected: "an attribute name",
                            found: key.kind(),
                        });
                    };
                    if name.is_empty() || name.contains('.') {
                        return Err(TemplateRefusal::UnknownFilter {
                            name: "map(attribute=…)".into(),
                        });
                    }
                    // The existing field and its provenance. Avoid
                    // dereferencing namespace aliases or amplifying a value.
                    let mut mapped = Vec::with_capacity(items.len());
                    for item in items.iter() {
                        self.session.step()?;
                        let Value::Map(fields) = item else {
                            return Err(TemplateRefusal::TypeMismatch {
                                path: spelling.into(),
                                expected: "a map for attribute selection",
                                found: item.kind(),
                            });
                        };
                        let field = entry(self.session, fields, name)?
                            .cloned()
                            .unwrap_or(Value::Unset(MISSING_KEY));
                        self.session.copy(field.text_size())?;
                        mapped.push(field);
                    }
                    return Ok(Value::list(mapped));
                }
                let named = match arguments.first() {
                    Some(Value::Text(name, _)) => Filter::parse(name)?,
                    _ => {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: spelling.to_owned(),
                            expected: "the name of a filter, which is what `map` applies",
                            found: arguments.first().map_or("nothing", Value::kind),
                        });
                    }
                };
                if named.arity().0 != 0 || matches!(named, Filter::Map) {
                    return Err(TemplateRefusal::FilterArity {
                        name: "map".to_owned(),
                        given: 1,
                        expected: 0,
                    });
                }
                let mut mapped = Vec::with_capacity(items.len());
                for item in items.iter() {
                    mapped.push(self.apply_filter(named, item.clone(), &[], &[], spelling)?);
                }
                Ok(Value::list(mapped))
            }
            (Filter::Unique, Value::List(items)) => {
                order(self.session, &Value::List(Rc::clone(&items)))?;
                let case_sensitive = case_sensitive(keywords, spelling)?;
                let mut seen = std::collections::BTreeSet::new();
                let mut kept = Vec::new();
                for item in Rc::unwrap_or_clone(items) {
                    self.session.step()?;
                    let key = match &item {
                        Value::None => UniqueKey::None,
                        Value::Number(number) => UniqueKey::Number(*number),
                        Value::Bool(flag) => UniqueKey::Number(i64::from(*flag)),
                        Value::Text(text, _) if case_sensitive => UniqueKey::Text(text.clone()),
                        Value::Text(text, _) => UniqueKey::Text(text.to_lowercase()),
                        other => {
                            return Err(TemplateRefusal::TypeMismatch {
                                path: spelling.to_owned(),
                                expected: "text, a number, a boolean or none, which `unique` compares",
                                found: other.kind(),
                            });
                        }
                    };
                    if seen.insert(key) {
                        kept.push(item);
                    }
                }
                made(self.session, Value::list(kept))
            }
            (Filter::Join, Value::List(items)) => {
                let (separator, separator_from) = match arguments.first() {
                    Some(separator) => separator.used(spelling)?.render_text(spelling)?,
                    None => (String::new(), Provenance::none()),
                };
                let mut joined = String::new();
                let mut provenance = Provenance::none();
                // held while it is built and released, as `~` is: a `set` charges what it binds
                for (index, item) in items.iter().enumerate() {
                    self.session.step()?;
                    if index > 0 {
                        self.session.hold(separator.len() as u64)?;
                        provenance.append(&separator_from, joined.len());
                        joined.push_str(&separator);
                    }
                    let (text, from) = item.used(spelling)?.render_text(spelling)?;
                    self.session.hold(text.len() as u64)?;
                    provenance.append(&from, joined.len());
                    joined.push_str(&text);
                }
                self.session.release(joined.len() as u64);
                Ok(Value::Text(joined, provenance))
            }
            (Filter::Replace, Value::Text(text, provenance)) => {
                let (Some(Value::Text(old, _)), Some(Value::Text(new, new_from))) =
                    (arguments.first(), arguments.get(1))
                else {
                    return Err(TemplateRefusal::TypeMismatch {
                        path: spelling.to_owned(),
                        expected: "two texts, what `replace` looks for and what it writes",
                        found: arguments
                            .iter()
                            .find(|argument| !matches!(argument, Value::Text(..)))
                            .map_or("another number of arguments", Value::kind),
                    });
                };
                if old.is_empty() {
                    // Python inserts `new` between every character; no template this build reads writes it
                    return Err(TemplateRefusal::TypeMismatch {
                        path: spelling.to_owned(),
                        expected: "a non-empty text for `replace` to look for",
                        found: "an empty one",
                    });
                }
                // the result's length is known before it is built, so a replacement that grows a text past the budget
                // is refused before it is allocated
                let mut occurrences = Vec::new();
                for (at, _) in text.match_indices(old.as_str()) {
                    self.session.step()?;
                    occurrences.push(at);
                }
                // each occurrence reads the text's client ranges
                self.session
                    .read((occurrences.len() as u64).saturating_mul(provenance.byte_size()))?;
                let length = (text.len() as u64).saturating_add(
                    (occurrences.len() as u64)
                        .saturating_mul(new.len() as u64)
                        .saturating_sub(
                            (occurrences.len() as u64).saturating_mul(old.len() as u64),
                        ),
                );
                self.session.hold(length)?;
                let mut replaced = String::with_capacity(usize::try_from(length).unwrap_or(0));
                let mut replaced_from = Provenance::none();
                let mut kept_from = 0_usize;
                for at in occurrences {
                    replaced_from.append(&provenance.within(kept_from, at), replaced.len());
                    replaced.push_str(&text[kept_from..at]);
                    let start = replaced.len();
                    replaced.push_str(new);
                    let end = at.saturating_add(old.len());
                    if provenance.within(at, end).is_empty() {
                        replaced_from.append(new_from, start);
                    } else {
                        replaced_from.push(start..replaced.len());
                    }
                    kept_from = end;
                }
                replaced_from.append(&provenance.within(kept_from, text.len()), replaced.len());
                replaced.push_str(&text[kept_from..]);
                self.session.release(length);
                Ok(Value::Text(replaced, replaced_from))
            }
            (Filter::Replace, other) => Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "text, which `replace` rewrites",
                found: other.kind(),
            }),
            (Filter::List | Filter::Map | Filter::Sort | Filter::Unique | Filter::Join, other) => {
                Err(TemplateRefusal::TypeMismatch {
                    path: spelling.to_owned(),
                    expected: "a list, which `map`, `list`, `sort`, `unique` and `join` walk",
                    found: other.kind(),
                })
            }
            (Filter::DictSort, other) => Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a map, which `dictsort` orders",
                found: other.kind(),
            }),
            (Filter::String, held) => {
                walk(self.session, &held)?;
                let (text, provenance) = held.as_text(spelling)?;
                made(self.session, Value::Text(text, provenance))
            }
            // Escaping moves bytes, so the encoding is a client's as a whole if any text inside the
            // value was: conservative, and the safe direction (see `crate::provenance`).
            (Filter::ToJson, held) => {
                walk(self.session, &held)?;
                let json = held.to_json(spelling)?;
                self.session.hold(json.len() as u64)?;
                self.session.release(json.len() as u64);
                let provenance = if held_has_content(&held) {
                    Provenance::whole(json.len())
                } else {
                    Provenance::none()
                };
                Ok(Value::Text(json, provenance))
            }
            (Filter::Items, held @ Value::Map(_)) => {
                made(self.session, Value::list(pairs_of(held)))
            }
            // Rust's white space, which is Python's `str.isspace` less U+001C..U+001F; the
            // `.strip()` method below removes those four as well. Left as it was deliberately:
            // widening it could change a template this build already renders for another model.
            (Filter::Trim, Value::Text(text, provenance)) => {
                let start = text.len().saturating_sub(text.trim_start().len());
                let end = start.saturating_add(text.trim().len());
                Ok(Value::Text(
                    text.trim().to_owned(),
                    provenance.within(start, end),
                ))
            }
            // A case change can change a character's length, so the bytes do not stay in place.
            (Filter::Upper, Value::Text(text, provenance)) => {
                let upper = text.to_uppercase();
                let provenance = provenance.derived(upper.len());
                Ok(Value::Text(upper, provenance))
            }
            (Filter::Lower, Value::Text(text, provenance)) => {
                let lower = text.to_lowercase();
                let provenance = provenance.derived(lower.len());
                Ok(Value::Text(lower, provenance))
            }
            (Filter::Length, Value::Text(text, _)) => {
                Ok(Value::Number(text.chars().count() as i64))
            }
            (Filter::Length, Value::List(items)) => Ok(Value::Number(items.len() as i64)),
            (Filter::Length, Value::Map(entries)) => Ok(Value::Number(entries.len() as i64)),
            // a client's own value may be another kind than the text the template expects: a schema's `type` is a list
            (Filter::Trim | Filter::Upper | Filter::Lower, held) => {
                let text = self.apply_filter(Filter::String, held, &[], &[], spelling)?;
                self.apply_filter(filter, text, arguments, keywords, spelling)
            }
            (Filter::Items, other) => Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a map, which `items` walks",
                found: other.kind(),
            }),
            (Filter::Length, other) => Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "something with a length",
                found: other.kind(),
            }),
            (Filter::Default, _) => unreachable_binary(spelling),
        }
    }

    /// One call: a named function of the closed set, or a macro the template defined.
    fn call(
        &mut self,
        name: &str,
        arguments: &[Argument],
        spelling: &str,
    ) -> TemplateResult<Value> {
        self.session.step()?;
        match Function::parse(name) {
            Some(Function::Namespace) => {
                let mut entries = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    let Some(key) = argument.name.clone() else {
                        return Err(TemplateRefusal::MalformedSource {
                            at: 0,
                            reason: "passes a positional argument to `namespace`, which takes only \
                                     named ones",
                        });
                    };
                    let value = self.eval(&argument.value, spelling)?;
                    entries.push((key, value));
                }
                if self.namespaces.len() >= MAX_NAMESPACES {
                    return Err(TemplateRefusal::MalformedSource {
                        at: 0,
                        reason: "creates more namespaces than this subset holds",
                    });
                }
                self.session.hold(NAMESPACE_BYTES)?;
                for (key, value) in &entries {
                    self.session.hold(key.len() as u64)?;
                    keep(self.session, value)?;
                }
                self.namespaces.push(entries);
                Ok(Value::Namespace(self.namespaces.len().saturating_sub(1)))
            }
            Some(Function::RaiseException) => {
                let Some(argument) = arguments.first() else {
                    return Err(TemplateRefusal::TemplateRaised {
                        message: String::new(),
                    });
                };
                if argument.name.is_some() || arguments.len() != 1 {
                    return Err(TemplateRefusal::MalformedSource {
                        at: 0,
                        reason: "calls `raise_exception` with something other than one message",
                    });
                }
                let value = self.eval(&argument.value, spelling)?;
                Err(TemplateRefusal::TemplateRaised {
                    message: value.render(spelling)?,
                })
            }
            Some(Function::StrftimeNow) => {
                let date = match self.lookup(name, spelling)?.used(spelling)? {
                    Value::Clock(date) => *date,
                    other => {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: spelling.to_owned(),
                            expected: "a clock, which `strftime_now` is",
                            found: other.kind(),
                        });
                    }
                };
                let [argument] = arguments else {
                    return Err(TemplateRefusal::MalformedSource {
                        at: 0,
                        reason: "calls `strftime_now` with something other than one format",
                    });
                };
                if argument.name.is_some() {
                    return Err(TemplateRefusal::MalformedSource {
                        at: 0,
                        reason: "calls `strftime_now` with something other than one format",
                    });
                }
                let format = match self.eval(&argument.value, spelling)?.used(spelling)? {
                    Value::Text(text, _) => text.clone(),
                    other => {
                        return Err(TemplateRefusal::TypeMismatch {
                            path: spelling.to_owned(),
                            expected: "a format, which `strftime_now` takes as text",
                            found: other.kind(),
                        });
                    }
                };
                let written =
                    date.format(&format)
                        .map_err(|reason| TemplateRefusal::UnknownCallable {
                            name: format!("strftime_now with {reason}"),
                        })?;
                Ok(Value::Text(written, Provenance::none()))
            }
            Some(Function::Range) => {
                let mut bounds = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    if argument.name.is_some() {
                        return Err(TemplateRefusal::MalformedSource {
                            at: 0,
                            reason: "calls `range` with a named argument",
                        });
                    }
                    match self.eval(&argument.value, spelling)?.used(spelling)? {
                        Value::Number(number) => bounds.push(*number),
                        other => {
                            return Err(TemplateRefusal::TypeMismatch {
                                path: spelling.to_owned(),
                                expected: "a number, which a `range` bound is",
                                found: other.kind(),
                            });
                        }
                    }
                }
                // Python's `range`: a stop, a start and a stop, or a start, a stop and a step (never zero)
                let (start, stop, step) = match bounds.as_slice() {
                    [stop] => (0, *stop, 1),
                    [start, stop] => (*start, *stop, 1),
                    [start, stop, step] if *step != 0 => (*start, *stop, *step),
                    [_, _, _] => {
                        return Err(TemplateRefusal::MalformedSource {
                            at: 0,
                            reason: "calls `range` with a step of zero",
                        });
                    }
                    _ => {
                        return Err(TemplateRefusal::MalformedSource {
                            at: 0,
                            reason: "calls `range` with other than one, two or three bounds",
                        });
                    }
                };
                let span = if step > 0 {
                    stop.saturating_sub(start)
                } else {
                    start.saturating_sub(stop)
                };
                let count = if span <= 0 {
                    0
                } else {
                    (span - 1) / step.saturating_abs() + 1
                };
                if count > MAX_RANGE {
                    return Err(TemplateRefusal::MalformedSource {
                        at: 0,
                        reason: "calls `range` past the integers this subset answers",
                    });
                }
                let list = Value::list(
                    (0..count)
                        .map(|index| {
                            Value::Number(start.saturating_add(index.saturating_mul(step)))
                        })
                        .collect(),
                );
                made(self.session, list)
            }
            None => self.call_macro(name, arguments, spelling),
        }
    }

    fn call_macro(
        &mut self,
        name: &str,
        arguments: &[Argument],
        spelling: &str,
    ) -> TemplateResult<Value> {
        let Some(definition) = self.macros.iter().find(|held| held.name == name).cloned() else {
            return Err(TemplateRefusal::UnknownCallable {
                name: name.to_owned(),
            });
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(TemplateRefusal::NestingTooDeep {
                depth: self.call_depth.saturating_add(1),
                allowed: MAX_CALL_DEPTH,
            });
        }

        // Bind the parameters before anything is redirected, so an argument that refuses does so
        // with the caller's scope still in place.
        let mut bound: Vec<(String, Value)> = Vec::with_capacity(definition.parameters.len());
        let mut positional = arguments.iter().filter(|argument| argument.name.is_none());
        for (parameter, default) in &definition.parameters {
            let named = arguments
                .iter()
                .find(|argument| argument.name.as_deref() == Some(parameter.as_str()));
            let value = if let Some(argument) = named {
                self.eval(&argument.value, spelling)?
            } else if let Some(argument) = positional.next() {
                self.eval(&argument.value, spelling)?
            } else if let Some(expression) = default {
                self.eval(&expression.root, &expression.spelling)?
            } else {
                return Err(TemplateRefusal::MacroArgumentMissing {
                    macro_name: name.to_owned(),
                    parameter: parameter.clone(),
                });
            };
            bound.push((parameter.clone(), value));
        }
        if positional.next().is_some() {
            return Err(TemplateRefusal::MacroArgumentMissing {
                macro_name: name.to_owned(),
                parameter: "one more than it declares".to_owned(),
            });
        }
        for argument in arguments {
            if let Some(given) = &argument.name
                && !definition
                    .parameters
                    .iter()
                    .any(|(parameter, _)| parameter == given)
            {
                return Err(TemplateRefusal::MacroArgumentMissing {
                    macro_name: name.to_owned(),
                    parameter: given.clone(),
                });
            }
        }

        let mut charged = 0_u64;
        for (key, value) in &bound {
            self.session.hold(key.len() as u64)?;
            charged = charged
                .saturating_add(key.len() as u64)
                .saturating_add(keep(self.session, value)?);
        }

        // **A macro sees the module scope and its own parameters, and not the caller's locals.**
        // That is Jinja's rule and it is the one that keeps a macro from reading a name the caller
        // happened to have. The caller's frames are set aside rather than copied, because frame 0
        // holds the whole conversation.
        let saved: Vec<LexicalScope> = self.scopes.drain(1..).collect();
        self.scopes.push(LexicalScope {
            names: bound,
            held: charged,
            turn: None,
        });
        self.capture.push((String::new(), Provenance::none()));
        self.call_depth = self.call_depth.saturating_add(1);

        let outcome = self.execute(&definition.body, 0);

        self.call_depth = self.call_depth.saturating_sub(1);
        let (captured, provenance) = self.capture.pop().unwrap_or_default();
        self.end_scope();
        self.scopes.extend(saved);
        // what the body wrote was charged as it was written; from here it is a value like any other
        self.session
            .release((captured.len() as u64).saturating_add(provenance.byte_size()));
        outcome?;
        Ok(Value::Text(captured, provenance))
    }
}

/// The arm the type system cannot rule out and the code above never reaches: `and`/`or` and
/// `default` are handled before their `match` is entered, because both are short-circuiting in a
/// way the general arm cannot express.
/// A filter's named argument, if the template wrote it. An unsupplied value is refused by name.
fn keyword<'a>(
    keywords: &'a [(String, Value)],
    name: &str,
    spelling: &str,
) -> TemplateResult<Option<&'a Value>> {
    keywords
        .iter()
        .find(|(held, _)| held == name)
        .map(|(_, value)| value.used(spelling))
        .transpose()
}

/// `case_sensitive=`: a boolean, `false` where the template wrote none (Jinja's default for `sort` and `unique`).
fn case_sensitive(keywords: &[(String, Value)], spelling: &str) -> TemplateResult<bool> {
    match keyword(keywords, "case_sensitive", spelling)? {
        None => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "true or false, which `case_sensitive` is",
            found: other.kind(),
        }),
    }
}

fn unreachable_binary(spelling: &str) -> TemplateResult<Value> {
    let _ = spelling;
    Err(TemplateRefusal::MalformedSource {
        at: 0,
        reason: "reaches an operator arm this subset handles elsewhere",
    })
}

/// `needle in haystack`. A key the map declares and does not supply ([`Value::Unset`]) is not in it, as a Python
/// dictionary that lacks the key answers (Qwen4-35B-A3B's template asks `'reasoning_content' in message`).
fn contains(
    session: &mut SandboxSession,
    haystack: &Value,
    needle: &Value,
    spelling: &str,
) -> TemplateResult<bool> {
    match (haystack, needle) {
        (Value::Map(entries), Value::Text(key, _)) => Ok(
            entry(session, entries, key)?.is_some_and(|value| !matches!(value, Value::Unset(_)))
        ),
        (Value::Text(text, _), Value::Text(part, _)) => {
            session.read(text.len() as u64)?;
            Ok(text.contains(part.as_str()))
        }
        (Value::List(items), _) => {
            walk(session, haystack)?;
            Ok(items.iter().any(|item| item.same(needle)))
        }
        (Value::Map(_) | Value::Text(..), other) => Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "text on the left of `in`, which is what a map key and a substring are",
            found: other.kind(),
        }),
        (other, _) => Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "a list, a map or text on the right of `in`",
            found: other.kind(),
        }),
    }
}

/// A flag as Python writes it.
const fn python_flag(flag: bool) -> &'static str {
    if flag { "True" } else { "False" }
}

/// Python's `repr()` of a text: in single quotes, in double ones where it holds a single quote and no double one.
fn write_python_string(out: &mut String, text: &str) {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for character in text.chars() {
        match character {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            _ if character == quote => out.extend(['\\', quote]),
            _ if character.is_ascii_control() => {
                out.push_str(&format!("\\x{:02x}", u32::from(character)));
            }
            _ => out.push(character),
        }
    }
    out.push(quote);
}

/// `base[key]`, by quoted key on a map or by integer position on a list.
fn index_value(
    session: &mut SandboxSession,
    base: &Value,
    key: &Value,
    spelling: &str,
) -> TemplateResult<Value> {
    match (base, key) {
        // **a key a map lacks is unsupplied, never a refusal by itself**: request data (a tool's schema) names the
        // keys it has, and a template asks `value['description']` of each before it writes it, as Jinja's undefined
        // answers ([`Value::is_undefined`])
        (Value::Map(entries), Value::Text(name, _)) => Ok(entry(session, entries, name)?
            .cloned()
            .unwrap_or(Value::Unset(MISSING_KEY))),
        (Value::List(items), Value::Number(position)) => {
            let resolved = resolve_position(*position, items.len()).ok_or(
                TemplateRefusal::IndexOutOfRange {
                    position: *position,
                    length: items.len() as u64,
                },
            )?;
            items
                .get(resolved)
                .cloned()
                .ok_or(TemplateRefusal::IndexOutOfRange {
                    position: *position,
                    length: items.len() as u64,
                })
        }
        (Value::Map(_) | Value::List(_), other) => Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "a quoted key for a map and an integer for a list",
            found: other.kind(),
        }),
        (scalar, Value::Text(..)) if scalar.is_scalar() => Ok(Value::Unset(NO_KEYS)),
        (other, _) => Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "a map or a list, which is what a subscript reads",
            found: other.kind(),
        }),
    }
}

/// A Python-style index into a sequence of `length`, or nothing if it is outside.
fn resolve_position(position: i64, length: usize) -> Option<usize> {
    let length = i64::try_from(length).ok()?;
    let resolved = if position < 0 {
        length.checked_add(position)?
    } else {
        position
    };
    if resolved < 0 || resolved >= length {
        return None;
    }
    usize::try_from(resolved).ok()
}

/// `base[start:stop:step]` over a list.
///
/// Lists only. Slicing text would be a second set of bounds rules for a value a prompt writes out
/// verbatim, and no template a model file declares asks for it.
fn slice_value(
    session: &mut SandboxSession,
    base: &Value,
    start: Option<i64>,
    stop: Option<i64>,
    step: Option<i64>,
    spelling: &str,
) -> TemplateResult<Value> {
    // **text is sliced by its characters**, as Python slices a `str` (Muse Glimmer's template cuts the closing brace
    // off a schema's JSON with `[:-1]`); each character kept keeps its own provenance
    let characters: Vec<(usize, char)> = match base {
        Value::Text(text, provenance) => {
            // a character is a dozen times the work of a byte copied, and reads the text's client ranges
            session.read(
                (text.len() as u64).saturating_mul(provenance.byte_size().saturating_add(16)),
            )?;
            text.char_indices().collect()
        }
        _ => Vec::new(),
    };
    let length = match base {
        Value::List(items) => items.len(),
        Value::Text(..) => characters.len(),
        _ => {
            return Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a list or text, which is what this subset slices",
                found: base.kind(),
            });
        }
    };
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(TemplateRefusal::MalformedSource {
            at: 0,
            reason: "slices with a step of zero",
        });
    }
    let length = i64::try_from(length).unwrap_or(i64::MAX);
    let clamp = |value: i64| -> i64 {
        let resolved = if value < 0 {
            value.saturating_add(length)
        } else {
            value
        };
        resolved.clamp(0, length)
    };
    let (first, limit) = if step > 0 {
        (start.map_or(0, clamp), stop.map_or(length, clamp))
    } else {
        (
            start.map_or(length.saturating_sub(1), |value| {
                clamp(value).min(length.saturating_sub(1))
            }),
            stop.map_or(-1, |value| {
                if value < 0 {
                    value.saturating_add(length).max(-1)
                } else {
                    value.min(length)
                }
            }),
        )
    };
    let mut positions = Vec::new();
    let mut position = first;
    while (step > 0 && position < limit) || (step < 0 && position > limit) {
        if let Ok(index) = usize::try_from(position)
            && index < usize::try_from(length).unwrap_or(usize::MAX)
        {
            positions.push(index);
        }
        position = match position.checked_add(step) {
            Some(next) => next,
            None => break,
        };
    }
    match base {
        Value::Text(_, provenance) => {
            let mut sliced = String::new();
            let mut sliced_from = Provenance::none();
            for index in positions {
                let Some((at, character)) = characters.get(index) else {
                    continue;
                };
                let end = at.saturating_add(character.len_utf8());
                sliced_from.append(&provenance.within(*at, end), sliced.len());
                sliced.push(*character);
            }
            Ok(Value::Text(sliced, sliced_from))
        }
        Value::List(items) => Ok(Value::list(
            positions
                .into_iter()
                .filter_map(|index| items.get(index).cloned())
                .collect(),
        )),
        _ => unreachable_binary(spelling),
    }
}

fn apply_method(
    session: &mut SandboxSession,
    method: Method,
    value: &Value,
    arguments: &[Value],
    spelling: &str,
) -> TemplateResult<Value> {
    if method == Method::Get {
        let Value::Map(entries) = value else {
            return Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a map, which `get` reads",
                found: value.kind(),
            });
        };
        let (Some(Value::Text(key, _)), true) = (arguments.first(), arguments.len() <= 2) else {
            return Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a quoted key and at most a default",
                found: "other arguments",
            });
        };
        return Ok(entry(session, entries, key)?
            .cloned()
            .unwrap_or_else(|| arguments.get(1).cloned().unwrap_or(Value::None)));
    }
    if method == Method::Strftime {
        return Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "a date, which `strftime` formats and no value of this build is",
            found: value.kind(),
        });
    }
    if method == Method::Items {
        let (Value::Map(_), true) = (value, arguments.is_empty()) else {
            return Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "a map and no argument, which `items()` reads",
                found: value.kind(),
            });
        };
        return Ok(Value::list(pairs_of(value.clone())));
    }
    let Value::Text(text, provenance) = value else {
        return Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "text, which is the only thing this subset calls a method on",
            found: value.kind(),
        });
    };
    // The strips take their argument or none; every other method takes exactly one text.
    let optional = matches!(
        method,
        Method::Strip | Method::LeftStrip | Method::RightStrip
    );
    if arguments.len() > 1 || (arguments.is_empty() && !optional) {
        return Err(TemplateRefusal::TypeMismatch {
            path: spelling.to_owned(),
            expected: "exactly one argument",
            found: "another number of them",
        });
    }
    let part = match arguments.first() {
        Some(Value::Text(part, _)) => Some(part.as_str()),
        None => None,
        Some(other) => {
            return Err(TemplateRefusal::TypeMismatch {
                path: spelling.to_owned(),
                expected: "one text argument, which every method of this subset takes",
                found: other.kind(),
            });
        }
    };
    // a text method goes through its text, `strip` looking each character up in the set it was given
    let set = if optional {
        part.map_or(1, str::len)
    } else {
        1
    };
    session.read((text.len() as u64).saturating_mul(set as u64))?;
    // Whitespace as Python's `str.strip()` reads it with no argument: `str.isspace`, which is
    // Unicode's white space and the four separators U+001C..U+001F that Rust's is not.
    //
    // The kept part is a sub-range of the text, so its provenance is the text's over that range.
    let stripped = |chars: Option<&str>, left: bool, right: bool| -> Value {
        let removes = |character: char| match chars {
            Some(set) => set.contains(character),
            None => character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character),
        };
        let mut start = 0_usize;
        let mut rest = text.as_str();
        if left {
            let kept = rest.trim_start_matches(removes);
            start = rest.len().saturating_sub(kept.len());
            rest = kept;
        }
        if right {
            rest = rest.trim_end_matches(removes);
        }
        let end = start.saturating_add(rest.len());
        Value::Text(rest.to_owned(), provenance.within(start, end))
    };
    Ok(match method {
        Method::StartsWith => Value::Bool(text.starts_with(part.unwrap_or_default())),
        Method::EndsWith => Value::Bool(text.ends_with(part.unwrap_or_default())),
        Method::Split => {
            let separator = part.unwrap_or_default();
            if separator.is_empty() {
                // Python refuses an empty separator; a split on whitespace is not in this subset.
                return Err(TemplateRefusal::TypeMismatch {
                    path: spelling.to_owned(),
                    expected: "a non-empty separator",
                    found: "an empty one",
                });
            }
            let mut pieces = Vec::new();
            let mut start = 0_usize;
            for piece in text.split(separator) {
                session.step()?;
                session.read(provenance.byte_size())?;
                let end = start.saturating_add(piece.len());
                pieces.push(Value::Text(piece.to_owned(), provenance.within(start, end)));
                start = end.saturating_add(separator.len());
            }
            Value::list(pieces)
        }
        Method::Strip => stripped(part, true, true),
        Method::LeftStrip => stripped(part, true, false),
        Method::RightStrip => stripped(part, false, true),
        Method::Get | Method::Items | Method::Strftime => unreachable_binary(spelling)?,
    })
}

/// A map's entries as the pairs `items` and `dictsort` answer; nothing for any other value.
fn pairs_of(value: Value) -> Vec<Value> {
    let Value::Map(entries) = value else {
        return Vec::new();
    };
    Rc::unwrap_or_clone(entries)
        .into_iter()
        .map(|(key, provenance, held)| Value::list(vec![Value::Text(key, provenance), held]))
        .collect()
}

/// The key of a pair [`pairs_of`] made.
fn first_text(pair: &Value) -> &str {
    match pair {
        Value::List(items) => match items.first() {
            Some(Value::Text(text, _)) => text,
            _ => "",
        },
        _ => "",
    }
}

/// Whether any text anywhere inside a value carries a client byte.
fn held_has_content(value: &Value) -> bool {
    let mut stack = vec![value];
    while let Some(held) = stack.pop() {
        match held {
            Value::Text(_, provenance) => {
                if !provenance.is_empty() {
                    return true;
                }
            }
            Value::List(items) => stack.extend(items.iter()),
            Value::Map(entries) => {
                for (_, key, item) in entries.iter() {
                    if !key.is_empty() {
                        return true;
                    }
                    stack.push(item);
                }
            }
            Value::Number(_)
            | Value::Decimal(_)
            | Value::Bool(_)
            | Value::None
            | Value::Unset(_)
            | Value::Namespace(_)
            | Value::Clock(_) => {}
        }
    }
    false
}
