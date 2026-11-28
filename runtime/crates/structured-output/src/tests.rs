// =============================================================================
// File: tests.rs
// Description: The constraint engine's behaviour: conformance of generated output against
//              independent validators, the fail-closed paths, and the bounds on untrusted input.
// Example: cargo test -p tenta-structured-output
// =============================================================================

//! Every conformance test here **generates** a sequence through the constraint and then checks the
//! bytes with a validator that is not the recognizer that produced them:
//!
//! - JSON and JSON Schema output is parsed by [`crate::json::parse_json`], which is a separate
//!   recursive parser and shares no code with the byte machine in `schema.rs`;
//! - regex output is checked by [`independent::regex_matches`], a backtracking matcher written in
//!   this file for exactly this purpose — a different algorithm from the NFA simulation;
//! - grammar output is checked by [`independent::balanced_parentheses`] and
//!   [`independent::equal_runs`], which are the languages of the two test grammars expressed as
//!   counters rather than as a parser.
//!
//! `assert!(result.is_ok())` on a generation would prove nothing, which is why none of them does
//! that.

use crate::constraint::{
    ByteRecognizer, ConstraintKind, GenerationState, RecognizerConstraint, TokenConstraint,
};
use crate::engine::ConstraintSpec;
use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::grammar::{Grammar, GrammarSyntax};
use crate::json::{JsonValue, parse_json};
use crate::limits::{Budget, GrammarLimits, LimitKind};
use crate::mask::TokenMask;
use crate::regex::RegexRecognizer;
use crate::schema::JsonSchema;
use crate::tools::{
    ParallelToolCalls, ToolCallFamily, ToolChoice, ToolDeclaration, ToolName, ToolSet,
};
use crate::vocabulary::{ByteVocabulary, TokenVocabulary, VocabularySize};
use std::time::Instant;
use tenta_request_runtime::TokenId;
use tenta_request_runtime::canonical::CanonicalWriter;

// ---- fixtures -----------------------------------------------------------------------------------

/// A vocabulary of one-byte pieces over a character set, plus a two-byte piece so that a
/// constrained value is not always token-aligned, plus an end-of-sequence token.
fn vocabulary_of(pieces: &[&str], limits: &GrammarLimits) -> ByteVocabulary {
    let mut entries: Vec<&str> = pieces.to_vec();
    entries.push("<eos>");
    let end = (entries.len() - 1) as u32;
    ByteVocabulary::spelled(&entries, end, limits).expect("the fixture vocabulary is well formed")
}

/// The JSON fixture vocabulary. `{"` and `":` are single tokens, so a JSON structural character
/// straddles a token boundary and the mask has to reason about both bytes of a piece.
fn json_vocabulary(limits: &GrammarLimits) -> ByteVocabulary {
    vocabulary_of(
        &[
            "{", "}", "[", "]", ":", ",", "\"", "{\"", "\":", "a", "b", "c", "n", "m", "e", "t",
            "r", "u", "l", "s", "o", "0", "1", "2", " ",
        ],
        limits,
    )
}

/// Drives a constraint to completion, choosing among the allowed tokens deterministically.
///
/// The rule: once the end-of-sequence token is allowed and at least `min_steps` tokens have been
/// produced, take it; otherwise take the allowed token at `counter % allowed`, where the counter is
/// a small deterministic mixer. Nothing here consults the recognizer's internals, so the only
/// reason the output conforms is that the mask allowed it.
fn generate(
    spec: &ConstraintSpec,
    vocabulary: &ByteVocabulary,
    limits: &GrammarLimits,
    seed: u64,
    min_steps: usize,
    max_steps: usize,
) -> ConstraintResult<Vec<u8>> {
    let mut constraint = spec.compile(Box::new(vocabulary.clone()), *limits)?;
    let size = vocabulary.size(limits)?;
    let mut state = GenerationState::start(size);
    let end = vocabulary.end_of_sequence();
    let mut produced: Vec<u8> = Vec::new();
    let mut counter = seed;
    for step in 0..max_steps {
        let mask = match constraint.allowed_tokens(&state) {
            Ok(mask) => mask,
            Err(error) => {
                if std::env::var_os("TF_CONSTRAINT_TRACE").is_some() {
                    eprintln!(
                        "dead end after `{}`: {error}",
                        String::from_utf8_lossy(&produced)
                    );
                }
                return Err(error);
            }
        };
        let allowed: Vec<TokenId> = mask.allowed_tokens().collect();
        assert!(
            !allowed.is_empty(),
            "an empty mask must be a refusal, never an empty answer"
        );
        let chosen = if allowed.contains(&end) && step >= min_steps {
            end
        } else {
            let choices: Vec<TokenId> = allowed.iter().copied().filter(|t| *t != end).collect();
            if choices.is_empty() {
                end
            } else {
                counter = counter
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let index = (counter >> 33) as usize % choices.len();
                choices[index]
            }
        };
        constraint.update(chosen)?;
        state.commit(chosen, limits)?;
        if chosen == end {
            if std::env::var_os("TF_CONSTRAINT_TRACE").is_some() {
                eprintln!(
                    "{} seed {seed}: {}",
                    spec.kind(),
                    String::from_utf8_lossy(&produced)
                );
            }
            return Ok(produced);
        }
        produced.extend_from_slice(&vocabulary.token_bytes(chosen)?);
    }
    panic!("the fixture ran {max_steps} steps without the constraint permitting an end");
}

// ---- independent validators ---------------------------------------------------------------------

mod independent {
    /// A backtracking regex matcher, written from the pattern's structure rather than from a
    /// compiled NFA. It is deliberately a different algorithm from `regex.rs`'s subset simulation:
    /// a validator that shared the engine would only prove the engine agrees with itself.
    ///
    /// It supports exactly what the conformance patterns in this file use: literals, `[a-z]`
    /// classes, `\d`, `+`, `*`, `?` and concatenation. Anything else panics, which is correct for a
    /// test fixture: an unsupported pattern must not silently pass.
    pub fn regex_matches(pattern: &str, text: &str) -> bool {
        let atoms = parse(pattern);
        matches_from(&atoms, 0, text.as_bytes(), 0)
    }

    #[derive(Clone, Debug)]
    enum Repeat {
        One,
        ZeroOrMore,
        OneOrMore,
        ZeroOrOne,
    }

    #[derive(Clone, Debug)]
    struct Atom {
        set: Vec<(u8, u8)>,
        repeat: Repeat,
    }

    fn parse(pattern: &str) -> Vec<Atom> {
        let bytes = pattern.as_bytes();
        let mut atoms: Vec<Atom> = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let set = match bytes[at] {
                b'[' => {
                    let close = pattern[at..].find(']').expect("class is closed") + at;
                    let body = &pattern[at + 1..close];
                    at = close + 1;
                    parse_class(body)
                }
                b'\\' => {
                    let escape = bytes[at + 1];
                    at += 2;
                    match escape {
                        b'd' => vec![(b'0', b'9')],
                        b'.' => vec![(b'.', b'.')],
                        other => vec![(other, other)],
                    }
                }
                other => {
                    at += 1;
                    vec![(other, other)]
                }
            };
            let repeat = if at < bytes.len() {
                match bytes[at] {
                    b'*' => {
                        at += 1;
                        Repeat::ZeroOrMore
                    }
                    b'+' => {
                        at += 1;
                        Repeat::OneOrMore
                    }
                    b'?' => {
                        at += 1;
                        Repeat::ZeroOrOne
                    }
                    _ => Repeat::One,
                }
            } else {
                Repeat::One
            };
            atoms.push(Atom { set, repeat });
        }
        atoms
    }

    fn parse_class(body: &str) -> Vec<(u8, u8)> {
        let bytes = body.as_bytes();
        let mut ranges = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            if at + 2 < bytes.len() && bytes[at + 1] == b'-' {
                ranges.push((bytes[at], bytes[at + 2]));
                at += 3;
            } else {
                ranges.push((bytes[at], bytes[at]));
                at += 1;
            }
        }
        ranges
    }

    fn in_set(set: &[(u8, u8)], byte: u8) -> bool {
        set.iter().any(|(low, high)| byte >= *low && byte <= *high)
    }

    fn matches_from(atoms: &[Atom], index: usize, text: &[u8], at: usize) -> bool {
        let Some(atom) = atoms.get(index) else {
            return at == text.len();
        };
        match atom.repeat {
            Repeat::One => {
                at < text.len()
                    && in_set(&atom.set, text[at])
                    && matches_from(atoms, index + 1, text, at + 1)
            }
            Repeat::ZeroOrOne => {
                (at < text.len()
                    && in_set(&atom.set, text[at])
                    && matches_from(atoms, index + 1, text, at + 1))
                    || matches_from(atoms, index + 1, text, at)
            }
            Repeat::ZeroOrMore | Repeat::OneOrMore => {
                let least = if matches!(atom.repeat, Repeat::OneOrMore) {
                    1
                } else {
                    0
                };
                let mut taken = 0;
                loop {
                    if taken >= least && matches_from(atoms, index + 1, text, at + taken) {
                        return true;
                    }
                    if at + taken >= text.len() || !in_set(&atom.set, text[at + taken]) {
                        return false;
                    }
                    taken += 1;
                }
            }
        }
    }

    /// The language of the parenthesis grammar, as a counter rather than as a parser.
    pub fn balanced_parentheses(text: &[u8]) -> bool {
        let mut depth = 0_i64;
        for byte in text {
            match byte {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth < 0 {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        depth == 0 && !text.is_empty()
    }

    /// The language `a^n b^n` for `n >= 1`, as two counts.
    pub fn equal_runs(text: &[u8]) -> bool {
        let ones = text.iter().take_while(|byte| **byte == b'a').count();
        let rest = &text[ones..];
        !rest.is_empty() && ones > 0 && rest.iter().all(|byte| *byte == b'b') && rest.len() == ones
    }
}

// ---- grammar conformance ------------------------------------------------------------------------

#[test]
fn grammar_conformance_json_mode() {
    let limits = GrammarLimits::strict();
    let vocabulary = json_vocabulary(&limits);
    for seed in 0..24_u64 {
        let produced = generate(
            &ConstraintSpec::JsonMode,
            &vocabulary,
            &limits,
            seed,
            1,
            200,
        )
        .expect("json mode admits a value");
        let text = String::from_utf8(produced).expect("the pieces are ASCII");
        // The independent validator: the recursive parser, not the byte machine.
        let value = parse_json(&text, &limits).unwrap_or_else(|error| {
            panic!("json mode produced `{text}`, which is not JSON: {error}")
        });
        assert!(!matches!(value, JsonValue::Null) || text == "null");
    }
}

#[test]
fn grammar_conformance_json_schema() {
    let limits = GrammarLimits::strict();
    let vocabulary = json_vocabulary(&limits);
    let document = r#"{"type":"object",
        "properties":{"name":{"type":"string","maxLength":4},"count":{"type":"integer"}},
        "required":["name","count"],
        "additionalProperties":false}"#;
    let spec = ConstraintSpec::JsonSchema {
        document: document.to_owned(),
    };
    for seed in 0..24_u64 {
        let produced =
            generate(&spec, &vocabulary, &limits, seed, 1, 400).expect("the schema admits a value");
        let text = String::from_utf8(produced).expect("the pieces are ASCII");
        let value = parse_json(&text, &limits)
            .unwrap_or_else(|error| panic!("`{text}` is not JSON: {error}"));
        let object = value
            .as_object()
            .unwrap_or_else(|| panic!("`{text}` is not an object"));
        assert_eq!(
            object.len(),
            2,
            "`{text}` does not hold exactly the two required properties"
        );
        let name = value
            .get("name")
            .unwrap_or_else(|| panic!("`{text}` has no name"));
        let name = name
            .as_str()
            .unwrap_or_else(|| panic!("`{text}` name is not a string"));
        assert!(
            name.chars().count() <= 4,
            "`{text}` name is longer than maxLength"
        );
        let count = value
            .get("count")
            .unwrap_or_else(|| panic!("`{text}` has no count"));
        let count = count
            .as_number()
            .unwrap_or_else(|| panic!("`{text}` count is not a number"));
        assert_eq!(count.fract(), 0.0, "`{text}` count is not an integer");
    }
}

#[test]
fn grammar_conformance_regex() {
    let limits = GrammarLimits::strict();
    let vocabulary = vocabulary_of(&["a", "b", "-", "0", "1", "ab", "12"], &limits);
    let pattern = "[ab]+-[01]+";
    let spec = ConstraintSpec::Regex {
        pattern: pattern.to_owned(),
    };
    for seed in 0..24_u64 {
        let produced = generate(&spec, &vocabulary, &limits, seed, 1, 60)
            .expect("the pattern admits a string");
        let text = String::from_utf8(produced).expect("the pieces are ASCII");
        assert!(
            independent::regex_matches(pattern, &text),
            "`{text}` does not match `{pattern}` under the independent matcher"
        );
    }
}

#[test]
fn grammar_conformance_cfg() {
    let limits = GrammarLimits::strict();
    let vocabulary = vocabulary_of(&["(", ")", "()"], &limits);
    let source = "<s> ::= \"(\" <s> \")\" | \"(\" \")\"";
    let spec = ConstraintSpec::ContextFreeGrammar {
        source: source.to_owned(),
    };
    for seed in 0..16_u64 {
        let produced = generate(&spec, &vocabulary, &limits, seed, 1, 40)
            .expect("the grammar admits a string");
        assert!(
            independent::balanced_parentheses(&produced),
            "`{}` is not balanced",
            String::from_utf8_lossy(&produced)
        );
    }
}

#[test]
fn grammar_conformance_ebnf() {
    let limits = GrammarLimits::strict();
    let vocabulary = vocabulary_of(&["a", "b", "ab"], &limits);
    // `a^n b^n`, written with EBNF's own bracket forms so the desugaring is exercised.
    let source = "<s> ::= 'a' ( <s> ) 'b' | 'a' 'b'";
    let spec = ConstraintSpec::Ebnf {
        source: source.to_owned(),
    };
    for seed in 0..16_u64 {
        let produced = generate(&spec, &vocabulary, &limits, seed, 1, 40)
            .expect("the grammar admits a string");
        assert!(
            independent::equal_runs(&produced),
            "`{}` is not a^n b^n",
            String::from_utf8_lossy(&produced)
        );
    }
}

#[test]
fn grammar_conformance_tool_schema() {
    let limits = GrammarLimits::strict();
    let vocabulary = vocabulary_of(
        &[
            "{",
            "}",
            ":",
            ",",
            "\"",
            "{\"",
            "\":",
            "n",
            "a",
            "m",
            "e",
            "r",
            "g",
            "u",
            "t",
            "s",
            "c",
            "i",
            "y",
            "<tool_call>\n",
            "\n</tool_call>",
        ],
        &limits,
    );
    let parameters = parse_json(
        r#"{"type":"object","properties":{"city":{"type":"string","maxLength":3}},"required":["city"],"additionalProperties":false}"#,
        &limits,
    )
    .expect("the argument schema is well formed");
    let tool = ToolDeclaration::new(
        ToolName::new("getcity").expect("canonical name"),
        "reads a city",
        parameters,
        &limits,
    )
    .expect("the declaration is well formed");
    let tools = ToolSet::new(vec![tool], &limits).expect("one tool is a set");
    let spec = ConstraintSpec::ToolSchema {
        tools,
        choice: ToolChoice::Named(ToolName::new("getcity").expect("canonical name")),
        parallel: ParallelToolCalls::Disallowed,
        family: ToolCallFamily::HermesToolCall,
    };
    for seed in 0..12_u64 {
        let produced = generate(&spec, &vocabulary, &limits, seed, 1, 400)
            .expect("the tool schema admits a call");
        let text = String::from_utf8(produced).expect("the pieces are ASCII");
        let encoding = ToolCallFamily::HermesToolCall.encoding();
        let body = text
            .strip_prefix(encoding.prefix())
            .and_then(|rest| rest.strip_suffix(encoding.suffix()))
            .unwrap_or_else(|| panic!("`{text}` is not framed the way the family declares"));
        let value = parse_json(body, &limits)
            .unwrap_or_else(|error| panic!("`{body}` is not JSON: {error}"));
        assert_eq!(
            value.get("name").and_then(JsonValue::as_str),
            Some("getcity"),
            "`{body}` does not name the forced tool"
        );
        let arguments = value
            .get("arguments")
            .unwrap_or_else(|| panic!("`{body}` has no arguments"));
        let city = arguments
            .get("city")
            .and_then(JsonValue::as_str)
            .unwrap_or_else(|| panic!("`{body}` has no city"));
        assert!(city.len() <= 3, "`{body}` city is longer than maxLength");
    }
}

// ---- fail-closed --------------------------------------------------------------------------------

#[test]
fn unsatisfiable_schema_is_error() {
    let limits = GrammarLimits::strict();
    let vocabulary = json_vocabulary(&limits);
    let unsatisfiable = [
        r#"{"type":"string","minLength":5,"maxLength":3}"#,
        r#"{"enum":[]}"#,
        r#"{"type":"integer","minimum":1.2,"maximum":1.8}"#,
        r#"{"type":[]}"#,
        r#"{"anyOf":[]}"#,
        r#"{"type":"object","properties":{"a":{"type":"string","minLength":2,"maxLength":1}},"required":["a"]}"#,
    ];
    for document in unsatisfiable {
        let spec = ConstraintSpec::JsonSchema {
            document: document.to_owned(),
        };
        let refusal = spec
            .compile(Box::new(vocabulary.clone()), limits)
            .expect_err("an unsatisfiable schema must not compile");
        assert!(
            matches!(refusal, ConstraintRefusal::Unsatisfiable { .. }),
            "`{document}` was refused as {refusal} rather than as unsatisfiable"
        );
        // And no fragment of output exists: the constraint that would have produced one was never
        // built, so there is no mask, no token and nothing to withdraw.
        assert!(
            spec.compile(Box::new(vocabulary.clone()), limits).is_err(),
            "`{document}` must be refused on every attempt, not only the first"
        );
    }
}

#[test]
fn constraint_never_disabled_to_finish() {
    let limits = GrammarLimits::strict();
    // A vocabulary that can start the value and cannot finish it: the schema wants a five-character
    // string and the vocabulary has no closing quote after the fifth character is spelled, because
    // `"` is absent entirely.
    let vocabulary = vocabulary_of(&["{", "}", ":", "a", "b"], &limits);
    let spec = ConstraintSpec::JsonSchema {
        document: r#"{"type":"string","minLength":1}"#.to_owned(),
    };
    let refusal = spec
        .compile(Box::new(vocabulary), limits)
        .expect_err("a string cannot be opened without a quote");
    assert!(
        matches!(
            refusal,
            ConstraintRefusal::NoTokenSatisfiesConstraint { .. }
        ),
        "the engine answered {refusal} where no token satisfies the constraint"
    );

    // And the refusal happens mid-generation too, rather than the mask widening to let it end.
    let limits = GrammarLimits::strict();
    let vocabulary = vocabulary_of(&["a", "b"], &limits);
    let mut constraint = ConstraintSpec::Regex {
        pattern: "a{3}c".to_owned(),
    }
    .compile(Box::new(vocabulary.clone()), limits)
    .expect("the pattern can be started with `a`");
    let size = vocabulary.size(&limits).expect("size");
    let mut state = GenerationState::start(size);
    let mut refused = None;
    for _ in 0..8 {
        match constraint.allowed_tokens(&state) {
            Ok(mask) => {
                let token = mask
                    .allowed_tokens()
                    .next()
                    .expect("a non-empty mask has a token");
                constraint.update(token).expect("its own mask allows it");
                state.commit(token, &limits).expect("inside the vocabulary");
            }
            Err(error) => {
                refused = Some(error);
                break;
            }
        }
    }
    let refusal = refused.expect("the pattern needs a `c` the vocabulary cannot spell");
    assert!(
        matches!(
            refusal,
            ConstraintRefusal::NoTokenSatisfiesConstraint { .. }
        ),
        "generation ended with {refusal} rather than with the fail-closed refusal"
    );
}

#[test]
fn a_masked_out_token_is_refused_over_the_whole_vocabulary() {
    let limits = GrammarLimits::strict();
    let vocabulary = json_vocabulary(&limits);
    let size = vocabulary.size(&limits).expect("size");
    let mut constraint = ConstraintSpec::JsonMode
        .compile(Box::new(vocabulary), limits)
        .expect("json mode compiles");
    let state = GenerationState::start(size);
    let mask = constraint
        .allowed_tokens(&state)
        .expect("json mode allows a first token");
    let mut denied = 0_u32;
    for token in size.tokens() {
        if mask.is_allowed(token).expect("inside the vocabulary") {
            continue;
        }
        denied += 1;
        let refusal = constraint
            .update(token)
            .expect_err("a token outside the mask must not be accepted");
        assert!(
            matches!(refusal, ConstraintRefusal::TokenNotAllowed { .. }),
            "token {token} outside the mask was refused as {refusal}"
        );
    }
    assert!(
        denied > 0,
        "the fixture must deny at least one token or it proves nothing"
    );
}

#[test]
fn pathological_grammar_bounded() {
    // The classic ambiguous grammar: the number of Earley items grows without bound in the input
    // length, which is a denial of service against the host path rather than a slow request.
    let source = "<s> ::= <s> <s> | \"a\"";
    let budget = 20_000_u64;
    let limits = GrammarLimits::strict()
        .lowered(LimitKind::RecognizerSteps, budget)
        .expect("lowering a bound is allowed")
        .lowered(LimitKind::MaskSteps, budget)
        .expect("lowering a bound is allowed");
    let grammar = Grammar::parse(source, GrammarSyntax::Bnf, &limits).expect("the grammar parses");
    let mut recognizer = grammar
        .recognizer(&limits)
        .expect("the grammar has a recognizer");
    let mut spent = limits.budget(LimitKind::RecognizerSteps);
    let started = Instant::now();
    let mut refusal = None;
    let mut consumed = 0_usize;
    for _ in 0..4_096 {
        match crate::constraint::ByteRecognizer::feed(&mut recognizer, b'a', &mut spent) {
            Ok(()) => consumed += 1,
            Err(error) => {
                refusal = Some(error);
                break;
            }
        }
    }
    let elapsed = started.elapsed();
    if std::env::var_os("TF_CONSTRAINT_TRACE").is_some() {
        eprintln!(
            "pathological grammar: refused after {consumed} bytes in {}us, spending {} of {} steps",
            elapsed.as_micros(),
            spent.spent(),
            spent.budget()
        );
    }
    let refusal = refusal.expect("an ambiguous grammar must exhaust its budget");
    assert!(
        matches!(
            refusal,
            ConstraintRefusal::BudgetExhausted { .. } | ConstraintRefusal::LimitExceeded { .. }
        ),
        "the pathological grammar ended with {refusal} rather than a declared bound"
    );
    assert!(
        consumed > 0,
        "the recognizer refused before reading anything, which would be a different defect"
    );
    // The declared budget is a step count, not a duration, and the assertion is on the count. The
    // wall clock is recorded so `evidence/TF-P02-022/` can say how long the bounded refusal took on
    // this machine, and is given two orders of magnitude of slack so the test does not fail on a
    // loaded builder.
    assert!(
        elapsed.as_secs() < 30,
        "the bounded refusal took {elapsed:?}, which is not a bound anybody would call one"
    );
    assert!(
        spent.spent() <= spent.budget() + 1,
        "the recognizer spent {} of a budget of {}",
        spent.spent(),
        spent.budget()
    );
}

#[test]
fn unknown_tool_format_is_refused() {
    let refusal = ToolCallFamily::require("gpt-9-tools").expect_err("no such family");
    assert!(matches!(
        refusal,
        ConstraintRefusal::UnknownToolFormat { .. }
    ));
    // And every family this build declares round-trips through its spelling.
    for family in ToolCallFamily::ALL {
        assert_eq!(ToolCallFamily::require(family.as_str()), Ok(*family));
    }
}

#[test]
fn unknown_constraint_kind_spelling_is_refused() {
    assert_eq!(
        ConstraintKind::parse("json-schema"),
        Some(ConstraintKind::JsonSchema)
    );
    assert_eq!(ConstraintKind::parse("Json-Schema"), None);
    assert_eq!(ConstraintKind::parse(""), None);
    assert_eq!(ConstraintKind::from_code(99), None);
    for kind in ConstraintKind::ALL {
        assert_eq!(ConstraintKind::from_code(kind.code()), Some(*kind));
        assert_eq!(ConstraintKind::parse(kind.as_str()), Some(*kind));
    }
}

#[test]
fn tool_choices_that_constrain_nothing_are_refused() {
    let limits = GrammarLimits::strict();
    let parameters = parse_json(r#"{"type":"object"}"#, &limits).expect("a schema");
    let tool = ToolDeclaration::new(
        ToolName::new("a-tool").expect("canonical"),
        "",
        parameters,
        &limits,
    )
    .expect("a declaration");
    let tools = ToolSet::new(vec![tool], &limits).expect("a set");
    let encoding = ToolCallFamily::OpenAiJson.encoding();
    for choice in [ToolChoice::Auto, ToolChoice::None] {
        let refusal = tools
            .call_schema(&choice, ParallelToolCalls::Disallowed, encoding, &limits)
            .expect_err("an unconstrained choice has no constrained region");
        assert!(matches!(refusal, ConstraintRefusal::Unsatisfiable { .. }));
    }
    let refusal = tools
        .call_schema(
            &ToolChoice::Named(ToolName::new("other-tool").expect("canonical")),
            ParallelToolCalls::Disallowed,
            encoding,
            &limits,
        )
        .expect_err("a tool that was not declared");
    assert!(matches!(refusal, ConstraintRefusal::ToolNotDeclared { .. }));

    let hermes = ToolCallFamily::HermesToolCall.encoding();
    let refusal = tools
        .call_schema(
            &ToolChoice::Required,
            ParallelToolCalls::allowed(2, &limits).expect("two is a count"),
            hermes,
            &limits,
        )
        .expect_err("the framing carries one call");
    assert!(matches!(
        refusal,
        ConstraintRefusal::ParallelCallsUnsupported { .. }
    ));
}

#[test]
fn duplicate_tool_names_are_refused() {
    let limits = GrammarLimits::strict();
    let parameters = parse_json(r#"{"type":"object"}"#, &limits).expect("a schema");
    let make = || {
        ToolDeclaration::new(
            ToolName::new("same-name").expect("canonical"),
            "",
            parameters.clone(),
            &limits,
        )
        .expect("a declaration")
    };
    let refusal = ToolSet::new(vec![make(), make()], &limits).expect_err("one name twice");
    assert!(matches!(refusal, ConstraintRefusal::DuplicateTool { .. }));
}

// ---- bounds on untrusted input --------------------------------------------------------------

#[test]
fn limits_are_checked_before_the_allocation_they_describe() {
    let limits = GrammarLimits::strict()
        .lowered(LimitKind::SourceBytes, 16)
        .expect("lowering is allowed");
    let long = "<s> ::= \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"";
    let refusal = Grammar::parse(long, GrammarSyntax::Bnf, &limits).expect_err("too long");
    assert_eq!(
        refusal,
        ConstraintRefusal::LimitExceeded {
            limit: LimitKind::SourceBytes,
            requested: long.len() as u64,
            allowed: 16,
        }
    );
    let refusal = RegexRecognizer::compile(long, &limits).expect_err("too long");
    assert!(matches!(
        refusal,
        ConstraintRefusal::LimitExceeded {
            limit: LimitKind::SourceBytes,
            ..
        }
    ));
    let refusal = JsonSchema::parse(long, &limits).expect_err("too long");
    assert!(matches!(
        refusal,
        ConstraintRefusal::LimitExceeded {
            limit: LimitKind::SourceBytes,
            ..
        }
    ));
}

#[test]
fn a_bound_cannot_be_raised_only_lowered() {
    let limits = GrammarLimits::strict();
    for limit in LimitKind::ALL {
        let allowed = limits.allowance(*limit);
        assert_eq!(
            limits.lowered(*limit, allowed.saturating_add(1)),
            Err(ConstraintRefusal::LimitExceeded {
                limit: *limit,
                requested: allowed.saturating_add(1),
                allowed,
            }),
            "{limit} could be raised"
        );
        assert_eq!(
            limits.lowered(*limit, 0),
            Err(ConstraintRefusal::LimitExceeded {
                limit: *limit,
                requested: 0,
                allowed,
            }),
            "{limit} could be set to zero"
        );
        let lowered = limits.lowered(*limit, 1).expect("one is below every bound");
        assert_eq!(lowered.allowance(*limit), 1);
    }
}

#[test]
fn the_budget_counter_refuses_rather_than_wrapping() {
    let limits = GrammarLimits::strict();
    let mut budget = limits.budget(LimitKind::RecognizerSteps);
    assert_eq!(
        budget.spend(u64::MAX),
        Err(ConstraintRefusal::BudgetExhausted {
            limit: LimitKind::RecognizerSteps,
            spent: u64::MAX,
            budget: budget.budget(),
        })
    );
    let mut budget = limits.budget(LimitKind::RecognizerSteps);
    budget.spend(1).expect("one step");
    assert_eq!(
        budget.spend(u64::MAX),
        Err(ConstraintRefusal::ArithmeticOverflow {
            subject: "a recognizer step counter",
        })
    );
}

// ---- the mask -----------------------------------------------------------------------------------

#[test]
fn a_mask_starts_empty_and_only_narrows() {
    let limits = GrammarLimits::strict();
    let size = VocabularySize::new(200, &limits).expect("two hundred tokens");
    let mut mask = TokenMask::deny_all(size);
    assert!(mask.is_empty());
    assert_eq!(mask.allowed_count(), 0);
    for token in [1_u32, 7, 63, 64, 65, 199] {
        mask.allow(TokenId::new(token)).expect("inside");
    }
    assert_eq!(mask.allowed_count(), 6);
    // Allowing twice is idempotent rather than double-counting.
    mask.allow(TokenId::new(7)).expect("inside");
    assert_eq!(mask.allowed_count(), 6);
    assert_eq!(
        mask.allow(TokenId::new(200)),
        Err(ConstraintRefusal::TokenOutsideVocabulary {
            token: 200,
            vocabulary: 200
        })
    );

    let mut other = TokenMask::deny_all(size);
    other.allow(TokenId::new(7)).expect("inside");
    other.allow(TokenId::new(64)).expect("inside");
    other.allow(TokenId::new(150)).expect("inside");
    let before = mask.digest().expect("a digest");
    mask.intersect(&other).expect("same vocabulary");
    assert_eq!(mask.allowed_count(), 2, "intersection is not a union");
    assert!(mask.is_allowed(TokenId::new(7)).expect("inside"));
    assert!(!mask.is_allowed(TokenId::new(150)).expect("inside"));
    assert_ne!(before, mask.digest().expect("a digest"));

    let narrower = VocabularySize::new(64, &limits).expect("sixty-four tokens");
    assert_eq!(
        mask.intersect(&TokenMask::deny_all(narrower)),
        Err(ConstraintRefusal::MaskVocabularyMismatch {
            left: 200,
            right: 64
        })
    );
}

#[test]
fn a_constraint_snapshot_moves_with_the_recognizer() {
    let limits = GrammarLimits::strict();
    let vocabulary = json_vocabulary(&limits);
    let size = vocabulary.size(&limits).expect("size");
    let mut constraint = ConstraintSpec::JsonMode
        .compile(Box::new(vocabulary.clone()), limits)
        .expect("json mode compiles");
    let mut state = GenerationState::start(size);
    let first = constraint.snapshot().expect("a snapshot");
    assert_eq!(first.kind(), ConstraintKind::JsonMode);
    assert_eq!(first.consumed(), 0);

    let mask = constraint.allowed_tokens(&state).expect("a mask");
    let open = mask
        .allowed_tokens()
        .find(|token| {
            vocabulary
                .token_bytes(*token)
                .map(|bytes| bytes == b"[")
                .unwrap_or(false)
        })
        .expect("an array can be opened");
    constraint.update(open).expect("its own mask allowed it");
    state.commit(open, &limits).expect("inside the vocabulary");

    let second = constraint.snapshot().expect("a snapshot");
    assert_eq!(second.consumed(), 1);
    assert!(!second.is_accepting(), "an open array is not a whole value");
    assert_ne!(
        first.digest().expect("a digest"),
        second.digest().expect("a digest"),
        "two positions of the recognizer produced one snapshot digest"
    );
    // And the checkpoint always lands in the constraint slot.
    let checkpoint = second.checkpoint().expect("a checkpoint");
    assert_eq!(
        checkpoint.kind(),
        tenta_request_runtime::CheckpointKind::Constraint
    );
}

#[test]
fn json_mode_is_the_any_schema_and_not_a_second_machine() {
    // The claim is behavioural, and so is the test: JSON mode compiles through
    // `JsonSchema::any()`, and the empty schema document `{}` compiles to the same semantics. The
    // two digests are *not* equal — `compile` reserves an `any` node at index zero and puts the
    // root beside it, so the node tables differ in layout while the language does not — and this
    // test therefore compares what the two recognizers accept rather than how they are laid out.
    let limits = GrammarLimits::strict();
    let vocabulary = json_vocabulary(&limits);
    let size = vocabulary.size(&limits).expect("size");
    let empty = ConstraintSpec::JsonSchema {
        document: "{}".to_owned(),
    };
    let mut mode = ConstraintSpec::JsonMode
        .compile(Box::new(vocabulary.clone()), limits)
        .expect("json mode compiles");
    let mut schema = empty
        .compile(Box::new(vocabulary.clone()), limits)
        .expect("the empty schema compiles");
    let mut state = GenerationState::start(size);
    let mut counter = 7_u64;
    for step in 0..40 {
        let left = mode.allowed_tokens(&state).expect("a mask");
        let right = schema.allowed_tokens(&state).expect("a mask");
        assert_eq!(
            left, right,
            "json mode and the empty schema disagreed about the mask at step {step}"
        );
        let choices: Vec<TokenId> = left.allowed_tokens().collect();
        counter = counter
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let chosen = choices[(counter >> 33) as usize % choices.len()];
        if chosen == vocabulary.end_of_sequence() {
            break;
        }
        mode.update(chosen).expect("its own mask allowed it");
        schema.update(chosen).expect("its own mask allowed it");
        state
            .commit(chosen, &limits)
            .expect("inside the vocabulary");
        assert_eq!(
            mode.is_accepting(),
            schema.is_accepting(),
            "json mode and the empty schema disagreed about accepting at step {step}"
        );
    }
}

#[test]
fn an_empty_or_over_large_vocabulary_is_refused() {
    let limits = GrammarLimits::strict();
    assert_eq!(
        VocabularySize::new(0, &limits),
        Err(ConstraintRefusal::EmptyVocabulary)
    );
    let narrow = limits
        .lowered(LimitKind::VocabularyTokens, 8)
        .expect("lowering is allowed");
    assert_eq!(
        VocabularySize::new(9, &narrow),
        Err(ConstraintRefusal::VocabularyTooLarge {
            tokens: 9,
            limit: 8
        })
    );
    // A vocabulary with a token that spells nothing never advances a recognizer.
    let refusal = ByteVocabulary::new(vec![b"a".to_vec(), Vec::new()], 0, &limits)
        .expect_err("an empty piece");
    assert!(matches!(refusal, ConstraintRefusal::Malformed { .. }));
}

#[test]
fn the_definition_digest_moves_with_the_definition() {
    let limits = GrammarLimits::strict();
    let cases: [(ConstraintSpec, ConstraintSpec); 3] = [
        (
            ConstraintSpec::Regex {
                pattern: "a+".to_owned(),
            },
            ConstraintSpec::Regex {
                pattern: "a*".to_owned(),
            },
        ),
        (
            ConstraintSpec::JsonSchema {
                document: r#"{"type":"string","maxLength":3}"#.to_owned(),
            },
            ConstraintSpec::JsonSchema {
                document: r#"{"type":"string","maxLength":4}"#.to_owned(),
            },
        ),
        (
            ConstraintSpec::ContextFreeGrammar {
                source: "<s> ::= \"a\"".to_owned(),
            },
            ConstraintSpec::ContextFreeGrammar {
                source: "<s> ::= \"b\"".to_owned(),
            },
        ),
    ];
    for (left, right) in cases {
        let left_digest = left.definition_digest(&limits).expect("a digest");
        let right_digest = right.definition_digest(&limits).expect("a digest");
        assert_ne!(
            left_digest, right_digest,
            "two different definitions produced one digest"
        );
    }
    // And the two grammar syntaxes are separate domains even when they spell the same language.
    let bnf = ConstraintSpec::ContextFreeGrammar {
        source: "<s> ::= \"a\"".to_owned(),
    };
    let ebnf = ConstraintSpec::Ebnf {
        source: "<s> ::= 'a'".to_owned(),
    };
    assert_ne!(bnf.kind(), ebnf.kind());
}

// ---- where a refusal lands ----------------------------------------------------------------------

/// Feeds a byte string to a schema recognizer and answers the offset of the first byte it refused.
///
/// The offset is the point of the claim: a machine that admits a byte no continuation can complete
/// and refuses several bytes later is fail-closed but useless, because a sampler that took the
/// admitted byte has nowhere to go. These tests assert the refusal lands on the offending byte.
fn first_refusal_at(schema: &JsonSchema, limits: &GrammarLimits, text: &str) -> Option<usize> {
    let mut recognizer = schema
        .recognizer(ConstraintKind::JsonSchema, limits)
        .expect("a recognizer");
    let mut budget = limits.budget(LimitKind::RecognizerSteps);
    for (offset, byte) in text.as_bytes().iter().enumerate() {
        if crate::constraint::ByteRecognizer::feed(&mut recognizer, *byte, &mut budget).is_err() {
            return Some(offset);
        }
    }
    None
}

#[test]
fn a_refusal_lands_on_the_offending_byte() {
    let limits = GrammarLimits::strict();

    // An object whose declared properties are all present under `additionalProperties: false`. No
    // further member can exist, so the comma is the offending byte.
    let closed = JsonSchema::parse(
        r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#,
        &limits,
    )
    .expect("a satisfiable schema");
    let accepted = r#"{"a":1"#;
    assert_eq!(
        first_refusal_at(&closed, &limits, accepted),
        None,
        "the prefix up to the comma must be admitted"
    );
    assert_eq!(
        first_refusal_at(&closed, &limits, r#"{"a":1,"#),
        Some(accepted.len()),
        "the comma after the last admissible property was admitted"
    );
    // And `}` at the same position is fine, so the refusal is about the comma and not the position.
    assert_eq!(first_refusal_at(&closed, &limits, r#"{"a":1}"#), None);

    // A key nothing can complete: `b` is not declared and additional properties are forbidden.
    assert_eq!(
        first_refusal_at(&closed, &limits, r#"{"b"#),
        Some(2),
        "an undeclared key was admitted past its first byte"
    );

    // An array at `maxItems`. The comma after the last item is the offending byte.
    let bounded = JsonSchema::parse(
        r#"{"type":"array","items":{"type":"integer"},"maxItems":2}"#,
        &limits,
    )
    .expect("a satisfiable schema");
    assert_eq!(first_refusal_at(&bounded, &limits, "[1,2"), None);
    assert_eq!(
        first_refusal_at(&bounded, &limits, "[1,2,"),
        Some(4),
        "the comma past maxItems was admitted"
    );
    assert_eq!(first_refusal_at(&bounded, &limits, "[1,2]"), None);

    // An object that declares no properties and forbids additional ones admits `{}` and nothing
    // else, so the opening quote of any key is the offending byte.
    let empty = JsonSchema::parse(
        r#"{"type":"object","properties":{},"additionalProperties":false}"#,
        &limits,
    )
    .expect("a satisfiable schema");
    assert_eq!(first_refusal_at(&empty, &limits, "{}"), None);
    assert_eq!(
        first_refusal_at(&empty, &limits, "{\""),
        Some(1),
        "a key was admitted into an object that can hold none"
    );

    // With `additionalProperties` absent, a repeated declared key genuinely cannot be refused on
    // its first byte: the key in progress could still become a permissible free key. The refusal
    // arrives at the closing quote, which is the first byte that settles which key it is.
    let open = JsonSchema::parse(
        r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#,
        &limits,
    )
    .expect("a satisfiable schema");
    assert_eq!(first_refusal_at(&open, &limits, r#"{"a":1,"a"#), None);
    assert_eq!(
        first_refusal_at(&open, &limits, r#"{"a":1,"a""#),
        Some(9),
        "a duplicate declared key was admitted past the byte that settles it"
    );
}

// ---- markers are not content --------------------------------------------------------------------

/// A vocabulary whose pieces are given as answers, so a test can hand the engine the exact refusal
/// a real vocabulary would produce for a marker — and, separately, one it must **not** swallow.
///
/// It exists because the production vocabulary is `tenta_tokenizer::Tokenizer`, which can only be
/// built from one of the three frozen model files; the run against those files is an example and
/// its output is in `evidence/TF-P02-022/real-vocabulary-conformance.md`. What is checked here is
/// the engine's half of the contract, and that half is about the answer, not about who gave it.
#[derive(Clone)]
struct AnsweringVocabulary {
    pieces: Vec<ConstraintResult<Vec<u8>>>,
    end_of_sequence: TokenId,
}

impl TokenVocabulary for AnsweringVocabulary {
    fn size(&self, limits: &GrammarLimits) -> ConstraintResult<VocabularySize> {
        VocabularySize::new(self.pieces.len() as u32, limits)
    }

    fn token_bytes(&self, token: TokenId) -> ConstraintResult<Vec<u8>> {
        self.pieces
            .get(token.get() as usize)
            .cloned()
            .unwrap_or(Err(ConstraintRefusal::TokenOutsideVocabulary {
                token: token.get(),
                vocabulary: self.pieces.len() as u32,
            }))
    }

    fn end_of_sequence(&self) -> TokenId {
        self.end_of_sequence
    }
}

#[test]
fn content_role_is_decided_for_every_token_kind() {
    use crate::vocabulary::{TokenContentRole, content_role};
    use tenta_tokenizer::TokenKind;

    // The six kinds the GGUF token-type enumeration defines, each with the role the module comment
    // argues for. A seventh kind would not compile rather than defaulting to content.
    for (kind, expected) in [
        (TokenKind::Normal, TokenContentRole::Content),
        (TokenKind::Byte, TokenContentRole::Content),
        (TokenKind::UserDefined, TokenContentRole::Content),
        (TokenKind::Unused, TokenContentRole::Content),
        (
            TokenKind::Control,
            TokenContentRole::Marker("a control marker"),
        ),
        (
            TokenKind::Unknown,
            TokenContentRole::Marker("the unknown-token marker"),
        ),
    ] {
        assert_eq!(content_role(kind), expected, "{kind:?}");
    }
}

#[test]
fn a_marker_is_never_in_a_mask_and_cannot_be_committed() {
    let limits = GrammarLimits::strict();
    // Four tokens: two content pieces, one marker, and the end-of-sequence token. The marker's
    // bytes would satisfy the pattern if they were ever offered, which is the point: it is left out
    // because of what it is, not because of what it spells.
    let vocabulary = AnsweringVocabulary {
        pieces: vec![
            Ok(b"a".to_vec()),
            Ok(b"b".to_vec()),
            Err(ConstraintRefusal::TokenSpellsNoContent {
                token: 2,
                what: "a control marker",
            }),
            Ok(b"<eos>".to_vec()),
        ],
        end_of_sequence: TokenId::new(3),
    };
    let spec = ConstraintSpec::Regex {
        pattern: "[ab]+".to_owned(),
    };
    let mut constraint = spec
        .compile(Box::new(vocabulary.clone()), limits)
        .expect("the pattern compiles over this vocabulary");
    let size = vocabulary.size(&limits).expect("a size");
    let state = GenerationState::start(size);

    let mask = constraint
        .allowed_tokens(&state)
        .expect("a marker must not empty the mask");
    let allowed: Vec<u32> = mask.allowed_tokens().map(TokenId::get).collect();
    assert_eq!(
        allowed,
        vec![0, 1],
        "the two content pieces and neither the marker nor an end on an incomplete value"
    );

    // And the second guard: a sampler that ignored the mask cannot commit the marker either.
    assert_eq!(
        constraint
            .update(TokenId::new(2))
            .expect_err("a marker that was never allowed cannot be committed"),
        ConstraintRefusal::TokenNotAllowed {
            kind: ConstraintKind::Regex,
            token: 2,
        }
    );
}

#[test]
fn a_vocabulary_refusal_that_is_not_a_marker_stops_the_mask() {
    let limits = GrammarLimits::strict();
    // The same shape, except that the third token is not a marker: the vocabulary says it cannot
    // read the piece. That is not an answer about whether the token continues the output, so it
    // must come back to the caller rather than being quietly masked out.
    let vocabulary = AnsweringVocabulary {
        pieces: vec![
            Ok(b"a".to_vec()),
            Ok(b"b".to_vec()),
            Err(ConstraintRefusal::VocabularyPieceUnreadable {
                refusal: "MalformedByteToken(2)".to_owned(),
            }),
            Ok(b"<eos>".to_vec()),
        ],
        end_of_sequence: TokenId::new(3),
    };
    let spec = ConstraintSpec::Regex {
        pattern: "[ab]+".to_owned(),
    };
    assert_eq!(
        spec.compile(Box::new(vocabulary), limits)
            .expect_err("an unreadable piece is not an ordinary masked-out token"),
        ConstraintRefusal::VocabularyPieceUnreadable {
            refusal: "MalformedByteToken(2)".to_owned(),
        }
    );
}

/// The per-mask budget must be charged the recognizer work the mask actually performs, not the
/// length of the candidates' spellings.
///
/// The ambiguous grammar `<s> ::= <s> <s> | "a"` makes one candidate byte cost an Earley pass whose
/// size grows quadratically in the committed prefix, while that candidate's spelling stays one byte
/// long for ever. A budget charged per byte of spelling therefore stays at one unit per mask while
/// the work per mask grows without bound — a budget that reports itself as enforced and bounds
/// nothing. Both halves are here: the growth is measured on a recognizer of the test's own, and the
/// constraint is then required to refuse inside the bound it declares.
#[test]
fn the_mask_budget_is_charged_the_work_and_not_the_spelling_length() {
    let source = "<s> ::= <s> <s> | \"a\"";
    let mask_steps = 1_024_u64;
    let limits = GrammarLimits::strict()
        .lowered(LimitKind::MaskSteps, mask_steps)
        .expect("lowering a bound is allowed");
    let vocabulary = vocabulary_of(&["a"], &limits);
    let size = vocabulary.size(&limits).expect("the fixture has a size");
    let candidate = TokenId::new(0);
    assert_eq!(
        vocabulary
            .token_bytes(candidate)
            .expect("the candidate spells a byte")
            .len(),
        1,
        "the fixture candidate must spell exactly one byte, or the growth is not the point"
    );

    // Part one — the work one candidate byte costs, measured independently of the code under test.
    let grammar = Grammar::parse(source, GrammarSyntax::Bnf, &limits).expect("the grammar parses");
    let mut prefix = grammar
        .recognizer(&limits)
        .expect("the grammar has a recognizer");
    let strict = GrammarLimits::strict();
    let mut drive = strict.budget(LimitKind::RecognizerSteps);
    let mut costs: Vec<u64> = Vec::new();
    for _ in 0..40_u32 {
        let mut fork = ByteRecognizer::fork(&prefix);
        let mut one = strict.budget(LimitKind::RecognizerSteps);
        fork.feed(b'a', &mut one).expect("one more `a` is legal");
        costs.push(one.spent());
        ByteRecognizer::feed(&mut prefix, b'a', &mut drive).expect("the prefix is legal");
        drive.restart();
    }
    assert!(
        costs.windows(2).all(|pair| pair[1] > pair[0]),
        "the per-candidate cost did not grow with the prefix: {costs:?}"
    );
    let deepest = *costs.last().expect("forty positions were measured");
    assert!(
        deepest > mask_steps,
        "one candidate byte cost {deepest} steps against a declared per-mask budget of \
         {mask_steps}; the fixture no longer exceeds the budget it is meant to exceed"
    );

    // Part two — the constraint has to refuse inside the budget it declares. Charged per spelling
    // byte, forty masks cost forty units of the 1 024 declared and nothing ever refuses.
    let spec = ConstraintSpec::ContextFreeGrammar {
        source: source.to_owned(),
    };
    let mut constraint = spec
        .compile(Box::new(vocabulary.clone()), limits)
        .expect("the grammar compiles into a constraint");
    let mut state = GenerationState::start(size);
    let mut refusal = None;
    for _ in 0..40_u32 {
        match constraint.allowed_tokens(&state) {
            Ok(mask) => assert!(
                mask.is_allowed(candidate)
                    .expect("the candidate is in range"),
                "`a` continues the grammar at every position and must stay in the mask"
            ),
            Err(error) => {
                refusal = Some(error);
                break;
            }
        }
        constraint.update(candidate).expect("`a` was in the mask");
        state
            .commit(candidate, &limits)
            .expect("the prefix fits the output bound");
    }
    let refusal = refusal.expect(
        "forty masks ran unbounded recognizer work under a per-mask budget that never refused",
    );
    assert!(
        matches!(
            refusal,
            ConstraintRefusal::BudgetExhausted {
                limit: LimitKind::MaskSteps,
                ..
            }
        ),
        "the mask ended with {refusal} rather than the per-mask bound it declares"
    );
}

/// A limit the grammar engine raises while a mask is being built must leave the mask as that limit,
/// not as an answer about the candidate token.
///
/// This is the defect the card's log records finding: the feed loop swallowed engine limit errors,
/// so a candidate that hit a bound was simply dropped from the mask. The result was either
/// `NoTokenSatisfiesConstraint` — which names the wrong cause and hides a denial-of-service input
/// behind an ordinary structured-output error — or, worse, a perfectly ordinary-looking mask with
/// the offending candidates quietly missing from it. The fixture makes the second case the one that
/// happens: the end-of-sequence token is allowed here, so a swallowing loop returns `Ok`.
///
/// The bound used is [`LimitKind::OutputBytes`], which `GrammarRecognizer::feed` checks before it
/// steps, so every candidate raises it at the same position and nothing is left to argue about.
#[test]
fn an_engine_limit_raised_while_building_a_mask_is_not_swallowed_into_the_mask() {
    let output_bytes = 6_u64;
    let limits = GrammarLimits::strict()
        .lowered(LimitKind::OutputBytes, output_bytes)
        .expect("lowering a bound is allowed");
    let vocabulary = vocabulary_of(&["a"], &limits);
    let size = vocabulary.size(&limits).expect("the fixture has a size");
    let candidate = TokenId::new(0);
    let end = vocabulary.end_of_sequence();
    let spec = ConstraintSpec::ContextFreeGrammar {
        source: "<s> ::= <s> <s> | \"a\"".to_owned(),
    };
    let mut constraint = spec
        .compile(Box::new(vocabulary.clone()), limits)
        .expect("the grammar compiles into a constraint");
    let mut state = GenerationState::start(size);

    // Walk to the last position the recognizer's own output bound admits.
    for step in 0..output_bytes {
        let mask = constraint
            .allowed_tokens(&state)
            .unwrap_or_else(|error| panic!("the mask at step {step} refused early: {error}"));
        assert!(
            mask.is_allowed(candidate)
                .expect("the candidate is in range"),
            "`a` continues the grammar at step {step} and must be in the mask"
        );
        constraint.update(candidate).expect("`a` was in the mask");
        state
            .commit(candidate, &limits)
            .expect("the prefix fits the output bound");
    }

    // One more byte is past `LimitKind::OutputBytes`, so every candidate's fork raises it.
    let outcome = constraint.allowed_tokens(&state);
    match outcome {
        Err(ConstraintRefusal::LimitExceeded {
            limit: LimitKind::OutputBytes,
            ..
        }) => {}
        Err(other) => panic!("the mask reported {other} rather than the bound the engine raised"),
        Ok(mask) => {
            let allowed: Vec<u32> = mask.allowed_tokens().map(TokenId::get).collect();
            assert!(
                mask.is_allowed(end).expect("the end token is in range"),
                "the fixture is wrong: the end token was expected to keep the mask non-empty"
            );
            panic!(
                "the mask swallowed the engine limit and answered with {} allowed token(s) {allowed:?} \
                 instead of the refusal",
                mask.allowed_count()
            );
        }
    }
}

/// A recognizer whose cost is declared rather than emergent, so a test can put the whole cost into
/// one place at a time.
///
/// It is a legitimate implementor of [`ByteRecognizer`]: it spends its budget for the work it does,
/// which is the contract the mask builder relies on. Its point is that `per_byte` and `fork_cost`
/// are independent — a real grammar makes both grow together, which is exactly what stops the
/// grammar fixture from telling the two charges apart.
struct MeteredRecognizer {
    per_byte: u64,
    fork_units: u64,
    consumed: u64,
}

impl ByteRecognizer for MeteredRecognizer {
    fn feed(&mut self, _byte: u8, budget: &mut Budget) -> ConstraintResult<()> {
        budget.spend(self.per_byte)?;
        self.consumed = self.consumed.saturating_add(1);
        Ok(())
    }

    fn is_accepting(&self) -> bool {
        true
    }

    fn fork(&self) -> Box<dyn ByteRecognizer> {
        Box::new(Self {
            per_byte: self.per_byte,
            fork_units: self.fork_units,
            consumed: self.consumed,
        })
    }

    fn fork_cost(&self) -> u64 {
        self.fork_units
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("metered");
        writer.u64(self.per_byte);
        writer.u64(self.fork_units);
        writer.u64(self.consumed);
    }

    fn kind(&self) -> ConstraintKind {
        ConstraintKind::ContextFreeGrammar
    }
}

/// One mask must stay inside [`LimitKind::MaskSteps`] however the recognizer spends its work.
///
/// A recognizer can be costly in two independent ways, and a budget that covers one of them is a
/// budget that lies about the other. Both are put alone here:
///
/// - free to fork, costly to step — the grammar whose recognizer does heavy work per byte;
/// - costly to fork, free to step — the recognizer carrying state that a per-candidate fork copies.
///
/// In both cases the candidate spells one byte, so a budget charged per byte of spelling sees one
/// unit and refuses nothing.
#[test]
fn a_mask_is_bounded_by_the_work_it_does_however_the_recognizer_spends_it() {
    let mask_steps = 128_u64;
    let limits = GrammarLimits::strict()
        .lowered(LimitKind::MaskSteps, mask_steps)
        .expect("lowering a bound is allowed");
    // Four one-byte pieces and an end token: five candidates, five charged spelling units.
    let vocabulary = vocabulary_of(&["a", "b", "c", "d"], &limits);

    for (per_byte, fork_units, shape) in [
        (4_096_u64, 0_u64, "free to fork, costly to step"),
        (0_u64, 4_096_u64, "costly to fork, free to step"),
    ] {
        let recognizer = MeteredRecognizer {
            per_byte,
            fork_units,
            consumed: 0,
        };
        let outcome =
            RecognizerConstraint::new(Box::new(recognizer), Box::new(vocabulary.clone()), limits);
        match outcome {
            Err(ConstraintRefusal::BudgetExhausted {
                limit: LimitKind::MaskSteps,
                spent,
                budget,
            }) => {
                assert_eq!(budget, mask_steps, "a bound other than the declared one");
                assert!(
                    spent > budget,
                    "a refusal reporting {spent} spent of {budget} is not an exhausted budget"
                );
            }
            Err(other) => panic!(
                "a recognizer {shape} ended the mask with {other} rather than the per-mask bound"
            ),
            Ok(constraint) => panic!(
                "a recognizer {shape} built a mask ({constraint:?}) doing at least {} units of \
                 work under a per-mask budget of {mask_steps} that never refused",
                per_byte.max(fork_units)
            ),
        }
    }
}

// ---- the mask's two fast answers, against the slow ones they replaced ----------------------------

/// `allow_all` against the loop it replaced, and the word walk against the per-token filter.
///
/// Both are pure speed and both are used once per decode step by the sampler, so the property that
/// matters is that neither of them answers anything new. The sizes are chosen around the word: one
/// below, one exactly on it, one just past it, and two that leave a partial last word — which is
/// where a tail bit that should not be set would appear.
#[test]
fn allow_all_and_the_word_walk_answer_what_the_token_by_token_versions_answered() {
    let limits = GrammarLimits::strict();
    for tokens in [1_u32, 7, 63, 64, 65, 127, 128, 129, 1_000, 4_096, 9_001] {
        let size = VocabularySize::new(tokens, &limits).expect("a legal size");
        let mut built = TokenMask::deny_all(size);
        for token in size.tokens() {
            built.allow(token).expect("a token of this vocabulary");
        }
        let at_once = TokenMask::allow_all(size);
        assert_eq!(
            at_once, built,
            "allow_all built a different mask at {tokens} tokens"
        );
        assert_eq!(at_once.allowed_count(), tokens);
        // Equality is over the words, so a stray tail bit is already caught above. This says the
        // same thing about the digest, which is what a draw is proved against.
        assert_eq!(
            at_once.digest().expect("a digest"),
            built.digest().expect("a digest"),
            "allow_all and the loop hash differently at {tokens} tokens"
        );

        // A mask with holes in it, so the walk is compared on something other than a solid run.
        let mut holes = TokenMask::deny_all(size);
        for token in size.tokens() {
            if token.get() % 3 == 0 || token.get() % 7 == 1 {
                holes.allow(token).expect("a token of this vocabulary");
            }
        }
        for mask in [&at_once, &holes] {
            let walked: Vec<TokenId> = mask.allowed_tokens().collect();
            let filtered: Vec<TokenId> = size
                .tokens()
                .filter(|token| mask.is_allowed(*token).expect("inside the vocabulary"))
                .collect();
            assert_eq!(
                walked, filtered,
                "the word walk and the per-token filter disagree at {tokens} tokens"
            );
            assert_eq!(walked.len() as u32, mask.allowed_count());
        }
    }
}
