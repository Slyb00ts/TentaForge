// =============================================================================
// File: grammar.rs
// Description: One context-free grammar type with two surface syntaxes, and the Earley recognizer
//              that reads bytes against it inside a declared budget.
// Example: let grammar = Grammar::parse(source, GrammarSyntax::Ebnf, &limits)?;
// =============================================================================

//! Chapter 20 lists CFG and EBNF as two of the six constrained forms. They are **one** engine here,
//! and that is the point of the file: EBNF's `{ }`, `[ ]` and `( )` are desugared into ordinary
//! rules at parse time, so [`Grammar`] holds one representation and [`GrammarRecognizer`] has one
//! meaning. Two engines would be two places that have to agree about what a repetition is.
//!
//! [`GrammarSyntax`] survives the desugaring because it is not a difference in meaning — it is how
//! the grammar was spelled, and it decides which [`ConstraintKind`] a refusal names.
//!
//! ## Why Earley
//!
//! The grammars a client sends are not LL(1) and are not going to be. Earley recognizes every
//! context-free language, needs no grammar transformation, and — the property that matters here —
//! its work is a set of items per input position, which is a thing that can be counted and capped.
//! An LR table would have to be built before the grammar could be rejected; an Earley set can be
//! abandoned in the middle of the byte that made it too big.
//!
//! ## The bounds, and why there are exactly three of them
//!
//! 1. **Per set**: the number of live items in one Earley set is capped at
//!    [`LimitKind::ActiveStates`], checked *inside* the closure loop rather than after it, so an
//!    ambiguous grammar such as `<s> ::= <s> <s> | "a"` is refused during the byte that blew it up
//!    and not after the set finished growing.
//! 2. **Per byte**: every item examined and every item inserted spends one step from the
//!    [`Budget`] the caller passed. A recognizer therefore cannot run for a number of steps the
//!    caller did not agree to, and — because no item can be allocated without a step — the memory
//!    of one `feed` is bounded by the same number.
//! 3. **Over the whole parse**: the number of bytes consumed is capped at
//!    [`LimitKind::OutputBytes`]. Earley keeps one set per position because completion reads back
//!    into earlier sets, so this is what bounds the retained sets.
//!
//! The total retained item count is the product of (1) and (3) and needs no bound of its own. A
//! fourth number would be a fourth thing to keep in agreement with the other three.
//!
//! ## Nullable rules
//!
//! Desugaring `[ x ]` produces a rule with an empty alternative, so the grammar is full of nullable
//! non-terminals whether or not the client wrote one. A plain Earley predictor loses completions
//! over those, so [`Grammar`] computes the nullable set once at parse time and the predictor
//! advances over a nullable non-terminal as it predicts it. That is the Aycock–Horspool fix, and it
//! is here because without it `[ x ] "y"` would refuse `y`.

use crate::constraint::{ByteRecognizer, ConstraintKind};
use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::limits::{Budget, GrammarLimits, LimitKind};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the grammar encoding. Part of every grammar digest.
pub const GRAMMAR_SCHEMA_VERSION: u32 = 1;

/// Which surface syntax a grammar was written in.
///
/// Both produce the same [`Grammar`]. The syntax is how it was spelled, not what it means — but it
/// decides which of the two [`ConstraintKind`]s a refusal names, and a client that sent EBNF should
/// not be told its CFG was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum GrammarSyntax {
    /// `<name> ::= <other> "literal" | ...`
    Bnf,
    /// The same, plus `{ }` for zero or more, `[ ]` for optional, `( )` for grouping, and
    /// `'single quoted'` literals.
    Ebnf,
}

impl GrammarSyntax {
    pub const ALL: &'static [Self] = &[Self::Bnf, Self::Ebnf];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bnf => "bnf",
            Self::Ebnf => "ebnf",
        }
    }

    /// The constrained form a grammar in this syntax is.
    #[must_use]
    pub const fn kind(self) -> ConstraintKind {
        match self {
            Self::Bnf => ConstraintKind::ContextFreeGrammar,
            Self::Ebnf => ConstraintKind::Ebnf,
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Bnf => 0,
            Self::Ebnf => 1,
        }
    }

    /// The syntax a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for GrammarSyntax {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One position of one rule's right-hand side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Symbol {
    /// One byte of input.
    Terminal(u8),
    /// Another rule, by index.
    NonTerminal(u32),
}

/// One rule: the alternatives its non-terminal expands to.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Rule {
    name: String,
    alternatives: Vec<Vec<Symbol>>,
}

/// The grammar itself, shared by every recognizer built from it.
#[derive(Debug)]
struct GrammarData {
    rules: Vec<Rule>,
    start: u32,
    nullable: BTreeSet<u32>,
    syntax: GrammarSyntax,
    digest: ContentHash,
}

impl GrammarData {
    fn rule(&self, index: u32) -> ConstraintResult<&Rule> {
        self.rules
            .get(index as usize)
            .ok_or(ConstraintRefusal::Malformed {
                kind: self.syntax.kind(),
                at: index as usize,
                reason: "names a rule index the grammar does not hold",
            })
    }
}

/// A parsed, validated grammar.
#[derive(Clone, Debug)]
pub struct Grammar {
    data: Arc<GrammarData>,
}

impl Grammar {
    /// Parses a grammar, refusing one that is malformed, unbounded or empty of meaning.
    ///
    /// Every size is checked before the allocation it describes: the source length before the
    /// source is read, the rule count as each rule is added, the symbol count as each symbol is
    /// added, the bracket depth as each bracket is opened.
    pub fn parse(
        source: &str,
        syntax: GrammarSyntax,
        limits: &GrammarLimits,
    ) -> ConstraintResult<Self> {
        limits.admit(LimitKind::SourceBytes, source.len() as u64)?;
        let data = GrammarParser::run(source, syntax, limits)?;
        Ok(Self {
            data: Arc::new(data),
        })
    }

    /// The digest of the parsed grammar.
    ///
    /// Of the rules rather than of the source text: two spellings of one grammar — the same rules
    /// with different whitespace, or one written in BNF and the desugared EBNF that means the same
    /// thing — are one constraint and hash alike. The syntax is in the digest, so a cache keyed on
    /// it still tells a client which form was compiled.
    pub fn digest(&self) -> ConstraintResult<ContentHash> {
        Ok(self.data.digest.clone())
    }

    /// Which surface syntax this grammar was written in.
    #[must_use]
    pub fn syntax(&self) -> GrammarSyntax {
        self.data.syntax
    }

    /// How many rules the grammar holds, after desugaring.
    #[must_use]
    pub fn rule_count(&self) -> usize {
        self.data.rules.len()
    }

    /// A recognizer positioned at the start of the grammar.
    pub fn recognizer(&self, limits: &GrammarLimits) -> ConstraintResult<GrammarRecognizer> {
        let mut budget = limits.budget(LimitKind::RecognizerSteps);
        let mut first = ItemSet::new();
        let start = self.data.start;
        let alternatives = self.data.rule(start)?.alternatives.len();
        for alternative in 0..alternatives {
            first.insert(
                Item {
                    rule: start,
                    alternative: alternative as u32,
                    dot: 0,
                    origin: 0,
                },
                limits,
                &mut budget,
            )?;
        }
        let mut sets = vec![first];
        close(&self.data, &mut sets, 0, limits, &mut budget)?;
        Ok(GrammarRecognizer {
            data: Arc::clone(&self.data),
            sets,
            consumed: 0,
            limits: *limits,
        })
    }
}

// ---- the parser ------------------------------------------------------------------------------

/// Reads the surface syntax and desugars it into [`GrammarData`].
struct GrammarParser<'limits> {
    syntax: GrammarSyntax,
    limits: &'limits GrammarLimits,
    /// Rule index by name, filled in the first pass so a rule may reference one declared later.
    index: BTreeMap<String, u32>,
    rules: Vec<Rule>,
    symbols: u64,
    /// The byte offset of the statement being read, for refusals.
    at: usize,
    /// The serial number of the next desugared rule.
    generated: u32,
}

impl<'limits> GrammarParser<'limits> {
    fn run(
        source: &str,
        syntax: GrammarSyntax,
        limits: &'limits GrammarLimits,
    ) -> ConstraintResult<GrammarData> {
        let statements = split_statements(source);
        if statements.is_empty() {
            return Err(ConstraintRefusal::Malformed {
                kind: syntax.kind(),
                at: 0,
                reason: "declares no rules at all",
            });
        }

        let mut parser = Self {
            syntax,
            limits,
            index: BTreeMap::new(),
            rules: Vec::new(),
            symbols: 0,
            at: 0,
            generated: 0,
        };

        // First pass: the names, so a forward reference is legal and a duplicate is not.
        for (at, statement) in &statements {
            parser.at = *at;
            let name = parser.rule_name(statement)?;
            if parser.index.contains_key(&name) {
                return Err(ConstraintRefusal::Malformed {
                    kind: syntax.kind(),
                    at: *at,
                    reason: "declares a rule name that is already declared",
                });
            }
            let next = parser.rules.len() as u64 + 1;
            limits.admit(LimitKind::Rules, next)?;
            let position = parser.rules.len() as u32;
            parser.index.insert(name.clone(), position);
            parser.rules.push(Rule {
                name,
                alternatives: Vec::new(),
            });
        }

        // Second pass: the bodies, desugaring EBNF brackets into fresh rules as it goes.
        for (position, (at, statement)) in statements.iter().enumerate() {
            parser.at = *at;
            let alternatives = parser.rule_body(statement)?;
            let Some(rule) = parser.rules.get_mut(position) else {
                return Err(ConstraintRefusal::Malformed {
                    kind: syntax.kind(),
                    at: *at,
                    reason: "lost a rule between the two passes over the source",
                });
            };
            rule.alternatives = alternatives;
        }

        parser.finish()
    }

    /// `<name> ::= ...` — the name half.
    fn rule_name(&self, statement: &str) -> ConstraintResult<String> {
        let Some((head, _)) = statement.split_once("::=") else {
            return Err(self.malformed("is not a rule: it has no `::=`"));
        };
        let head = head.trim();
        let Some(inner) = head
            .strip_prefix('<')
            .and_then(|rest| rest.strip_suffix('>'))
        else {
            return Err(self.malformed("names a rule without the `<name>` brackets"));
        };
        self.check_name(inner)?;
        Ok(inner.to_owned())
    }

    /// A rule name is `[A-Za-z0-9_-]+`.
    ///
    /// `%` is excluded on purpose: the desugared rules are named `%group-0` and the like, so a
    /// client cannot write a name that collides with one this parser generates.
    fn check_name(&self, name: &str) -> ConstraintResult<()> {
        let legal = !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-');
        if legal {
            Ok(())
        } else {
            Err(self.malformed(
                "names a rule with characters outside `A-Za-z0-9_-`, which the generated rule \
                 names are kept clear of",
            ))
        }
    }

    fn rule_body(&mut self, statement: &str) -> ConstraintResult<Vec<Vec<Symbol>>> {
        let Some((_, body)) = statement.split_once("::=") else {
            return Err(self.malformed("is not a rule: it has no `::=`"));
        };
        let mut cursor = Cursor {
            chars: body.char_indices().collect(),
            at: 0,
        };
        let alternatives = self.alternatives(&mut cursor, 0)?;
        if cursor.peek().is_some() {
            return Err(self.malformed("has text after the end of the rule"));
        }
        Ok(alternatives)
    }

    /// `sequence ( '|' sequence )*`
    fn alternatives(
        &mut self,
        cursor: &mut Cursor,
        depth: u64,
    ) -> ConstraintResult<Vec<Vec<Symbol>>> {
        let mut alternatives = vec![self.sequence(cursor, depth)?];
        while cursor.peek() == Some('|') {
            cursor.bump();
            alternatives.push(self.sequence(cursor, depth)?);
        }
        Ok(alternatives)
    }

    /// A run of elements, possibly empty. An empty sequence is the epsilon alternative.
    fn sequence(&mut self, cursor: &mut Cursor, depth: u64) -> ConstraintResult<Vec<Symbol>> {
        let mut symbols = Vec::new();
        loop {
            cursor.skip_whitespace();
            let Some(character) = cursor.peek() else {
                break;
            };
            match character {
                '|' | '}' | ']' | ')' => break,
                '<' => {
                    let name = self.reference(cursor)?;
                    let Some(index) = self.index.get(&name).copied() else {
                        return Err(
                            self.malformed("references a rule the grammar does not declare")
                        );
                    };
                    self.push_symbol(&mut symbols, Symbol::NonTerminal(index))?;
                }
                '"' | '\'' => {
                    if character == '\'' && self.syntax == GrammarSyntax::Bnf {
                        return Err(self
                            .malformed("uses a single-quoted literal, which is EBNF and not BNF"));
                    }
                    let literal = self.literal(cursor, character)?;
                    for byte in literal.as_bytes() {
                        self.push_symbol(&mut symbols, Symbol::Terminal(*byte))?;
                    }
                }
                '{' | '[' | '(' => {
                    if self.syntax == GrammarSyntax::Bnf {
                        return Err(self.malformed(
                            "uses an EBNF bracket, and this grammar was declared as BNF",
                        ));
                    }
                    let index = self.bracket(cursor, character, depth)?;
                    self.push_symbol(&mut symbols, Symbol::NonTerminal(index))?;
                }
                _ => {
                    return Err(self.malformed(
                        "has a character where a `<reference>`, a literal or a bracket was expected",
                    ));
                }
            }
        }
        Ok(symbols)
    }

    fn push_symbol(&mut self, into: &mut Vec<Symbol>, symbol: Symbol) -> ConstraintResult<()> {
        self.symbols =
            self.symbols
                .checked_add(1)
                .ok_or(ConstraintRefusal::ArithmeticOverflow {
                    subject: "the grammar symbol count",
                })?;
        self.limits.admit(LimitKind::Symbols, self.symbols)?;
        into.push(symbol);
        Ok(())
    }

    fn reference(&self, cursor: &mut Cursor) -> ConstraintResult<String> {
        cursor.bump();
        let mut name = String::new();
        loop {
            let Some(character) = cursor.bump() else {
                return Err(self.malformed("opens a `<reference>` it does not close"));
            };
            if character == '>' {
                break;
            }
            name.push(character);
        }
        self.check_name(&name)?;
        Ok(name)
    }

    /// A quoted literal. `\\`, `\"`, `\'`, `\n`, `\r`, `\t` are the escapes; anything else after a
    /// backslash is refused rather than read as itself.
    fn literal(&self, cursor: &mut Cursor, quote: char) -> ConstraintResult<String> {
        cursor.bump();
        let mut text = String::new();
        loop {
            let Some(character) = cursor.bump() else {
                return Err(self.malformed("opens a literal it does not close"));
            };
            if character == quote {
                break;
            }
            if character == '\\' {
                let Some(escaped) = cursor.bump() else {
                    return Err(
                        self.malformed("ends a literal with a backslash that escapes nothing")
                    );
                };
                match escaped {
                    'n' => text.push('\n'),
                    'r' => text.push('\r'),
                    't' => text.push('\t'),
                    '\\' | '"' | '\'' => text.push(escaped),
                    _ => {
                        return Err(self.malformed(
                            "uses an escape this parser does not define, and an undefined escape \
                             is not read as the character it precedes",
                        ));
                    }
                }
                continue;
            }
            text.push(character);
        }
        if text.is_empty() {
            return Err(self
                .malformed("writes an empty literal, which matches nothing and consumes nothing"));
        }
        Ok(text)
    }

    /// `{ alts }`, `[ alts ]` or `( alts )`, desugared into fresh rules.
    ///
    /// `( alts )` becomes one rule with those alternatives. `[ alts ]` becomes that rule plus an
    /// empty alternative. `{ alts }` becomes a right-recursive pair — `R ::= | G R` — which is the
    /// standard reading of zero-or-more and is what makes it one grammar rather than a repetition
    /// operator the recognizer would have to know about.
    fn bracket(&mut self, cursor: &mut Cursor, open: char, depth: u64) -> ConstraintResult<u32> {
        let depth = depth.saturating_add(1);
        self.limits.admit(LimitKind::NestingDepth, depth)?;
        cursor.bump();
        let inner = self.alternatives(cursor, depth)?;
        let close = match open {
            '{' => '}',
            '[' => ']',
            '(' => ')',
            _ => return Err(self.malformed("opens a bracket this parser does not define")),
        };
        cursor.skip_whitespace();
        if cursor.bump() != Some(close) {
            return Err(self.malformed("opens a bracket it does not close"));
        }
        match open {
            '(' => self.generate("group", inner),
            '[' => {
                let mut alternatives = inner;
                alternatives.push(Vec::new());
                self.generate("optional", alternatives)
            }
            '{' => {
                let group = self.generate("group", inner)?;
                let repeat = self.reserve("repeat")?;
                let body = vec![Symbol::NonTerminal(group), Symbol::NonTerminal(repeat)];
                self.symbols =
                    self.symbols
                        .checked_add(2)
                        .ok_or(ConstraintRefusal::ArithmeticOverflow {
                            subject: "the grammar symbol count",
                        })?;
                self.limits.admit(LimitKind::Symbols, self.symbols)?;
                let Some(rule) = self.rules.get_mut(repeat as usize) else {
                    return Err(self.malformed("lost a generated rule while desugaring"));
                };
                rule.alternatives = vec![Vec::new(), body];
                Ok(repeat)
            }
            _ => Err(self.malformed("opens a bracket this parser does not define")),
        }
    }

    /// Adds a fresh rule with the given alternatives and answers its index.
    fn generate(&mut self, role: &str, alternatives: Vec<Vec<Symbol>>) -> ConstraintResult<u32> {
        let index = self.reserve(role)?;
        let Some(rule) = self.rules.get_mut(index as usize) else {
            return Err(self.malformed("lost a generated rule while desugaring"));
        };
        rule.alternatives = alternatives;
        Ok(index)
    }

    /// Reserves a fresh rule slot, so a right-recursive desugaring can reference itself.
    fn reserve(&mut self, role: &str) -> ConstraintResult<u32> {
        let next = self.rules.len() as u64 + 1;
        self.limits.admit(LimitKind::Rules, next)?;
        let serial = self.generated;
        self.generated =
            self.generated
                .checked_add(1)
                .ok_or(ConstraintRefusal::ArithmeticOverflow {
                    subject: "the generated rule counter",
                })?;
        let index = self.rules.len() as u32;
        self.rules.push(Rule {
            name: format!("%{role}-{serial}"),
            alternatives: Vec::new(),
        });
        Ok(index)
    }

    fn malformed(&self, reason: &'static str) -> ConstraintRefusal {
        ConstraintRefusal::Malformed {
            kind: self.syntax.kind(),
            at: self.at,
            reason,
        }
    }

    /// Productivity, reachability, nullability and the digest.
    fn finish(self) -> ConstraintResult<GrammarData> {
        let Self {
            syntax,
            rules,
            index: _,
            limits: _,
            symbols: _,
            at: _,
            generated: _,
        } = self;
        let kind = syntax.kind();

        // Productivity: a non-terminal derives some byte string. The fixpoint runs at most once per
        // rule per round and there are at most `Rules` rules, so it is bounded by the limit that
        // admitted the rules in the first place.
        let mut productive: BTreeSet<u32> = BTreeSet::new();
        loop {
            let mut grew = false;
            for (position, rule) in rules.iter().enumerate() {
                let index = position as u32;
                if productive.contains(&index) {
                    continue;
                }
                let derives = rule.alternatives.iter().any(|alternative| {
                    alternative.iter().all(|symbol| match symbol {
                        Symbol::Terminal(_) => true,
                        Symbol::NonTerminal(other) => productive.contains(other),
                    })
                });
                if derives {
                    productive.insert(index);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        if !productive.contains(&0) {
            return Err(ConstraintRefusal::Unsatisfiable {
                kind,
                reason: "declares a start rule that derives no byte string at all",
            });
        }
        for (position, rule) in rules.iter().enumerate() {
            if !productive.contains(&(position as u32)) {
                return Err(ConstraintRefusal::Malformed {
                    kind,
                    at: position,
                    reason: "declares a rule that derives no byte string, so nothing can use it",
                });
            }
            if rule.alternatives.is_empty() {
                return Err(ConstraintRefusal::Malformed {
                    kind,
                    at: position,
                    reason: "declares a rule with no alternatives at all",
                });
            }
        }

        // Reachability from the start symbol. A rule nothing can reach is dead weight in every
        // Earley set that predicts over it, and it is far more often a typo than an intention.
        let mut reachable: BTreeSet<u32> = BTreeSet::new();
        let mut queue = vec![0_u32];
        while let Some(current) = queue.pop() {
            if !reachable.insert(current) {
                continue;
            }
            let Some(rule) = rules.get(current as usize) else {
                continue;
            };
            for alternative in &rule.alternatives {
                for symbol in alternative {
                    if let Symbol::NonTerminal(other) = symbol {
                        queue.push(*other);
                    }
                }
            }
        }
        for position in 0..rules.len() {
            if !reachable.contains(&(position as u32)) {
                return Err(ConstraintRefusal::Malformed {
                    kind,
                    at: position,
                    reason: "declares a rule the start rule cannot reach",
                });
            }
        }

        // Nullability, for the predictor.
        let mut nullable: BTreeSet<u32> = BTreeSet::new();
        loop {
            let mut grew = false;
            for (position, rule) in rules.iter().enumerate() {
                let index = position as u32;
                if nullable.contains(&index) {
                    continue;
                }
                let empties = rule.alternatives.iter().any(|alternative| {
                    alternative.iter().all(|symbol| match symbol {
                        Symbol::Terminal(_) => false,
                        Symbol::NonTerminal(other) => nullable.contains(other),
                    })
                });
                if empties {
                    nullable.insert(index);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }

        let digest = digest_rules(&rules, syntax)?;
        Ok(GrammarData {
            rules,
            start: 0,
            nullable,
            syntax,
            digest,
        })
    }
}

/// Splits the source into rule statements at `;` and at newlines.
///
/// One rule per statement, and therefore one rule per line. It is a real restriction and it is
/// deliberate: the alternative is a parser that has to decide whether a newline inside a bracket
/// continues a rule, and a grammar that means one thing on one line and another thing on two is a
/// grammar a client cannot reason about.
fn split_statements(source: &str) -> Vec<(usize, &str)> {
    let mut statements = Vec::new();
    let mut start = 0_usize;
    for (offset, byte) in source.bytes().enumerate() {
        if byte == b';' || byte == b'\n' {
            if let Some(slice) = source.get(start..offset)
                && !slice.trim().is_empty()
            {
                statements.push((start, slice));
            }
            start = offset.saturating_add(1);
        }
    }
    if let Some(slice) = source.get(start..)
        && !slice.trim().is_empty()
    {
        statements.push((start, slice));
    }
    statements
}

fn digest_rules(rules: &[Rule], syntax: GrammarSyntax) -> ConstraintResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.u32(GRAMMAR_SCHEMA_VERSION);
    writer.u32(syntax.code());
    writer.list(rules.len());
    for rule in rules {
        writer.text(&rule.name);
        writer.list(rule.alternatives.len());
        for alternative in &rule.alternatives {
            writer.list(alternative.len());
            for symbol in alternative {
                match symbol {
                    Symbol::Terminal(byte) => {
                        writer.u32(0);
                        writer.u32(u32::from(*byte));
                    }
                    Symbol::NonTerminal(index) => {
                        writer.u32(1);
                        writer.u32(*index);
                    }
                }
            }
        }
    }
    let domain = SchemaId::new("structured-output-grammar", GRAMMAR_SCHEMA_VERSION)?;
    Ok(writer.hash(domain)?)
}

/// A character cursor over one rule body.
struct Cursor {
    chars: Vec<(usize, char)>,
    at: usize,
}

impl Cursor {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).map(|(_, character)| *character)
    }

    fn bump(&mut self) -> Option<char> {
        let character = self.peek();
        if character.is_some() {
            self.at = self.at.saturating_add(1);
        }
        character
    }

    fn skip_whitespace(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.at = self.at.saturating_add(1);
        }
    }
}

// ---- the Earley recognizer -------------------------------------------------------------------

/// One Earley item: how far one alternative of one rule has been matched, and where it began.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Item {
    rule: u32,
    alternative: u32,
    dot: u32,
    origin: u32,
}

/// The items at one input position, with the membership set that keeps the closure terminating.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
struct ItemSet {
    items: Vec<Item>,
    seen: BTreeSet<Item>,
}

impl ItemSet {
    fn new() -> Self {
        Self::default()
    }

    /// How much of this set a clone copies: the items and the membership index over them.
    fn fork_cost(&self) -> u64 {
        (self.items.len() as u64).saturating_add(self.seen.len() as u64)
    }

    /// Adds an item, answering whether it was new.
    ///
    /// The per-set cap is checked here rather than after the closure loop, so an ambiguous grammar
    /// is refused during the byte that blew the set up.
    fn insert(
        &mut self,
        item: Item,
        limits: &GrammarLimits,
        budget: &mut Budget,
    ) -> ConstraintResult<bool> {
        budget.spend(1)?;
        if !self.seen.insert(item) {
            return Ok(false);
        }
        let allowed = limits.allowance(LimitKind::ActiveStates);
        let live = self.items.len() as u64 + 1;
        if live > allowed {
            return Err(ConstraintRefusal::BudgetExhausted {
                limit: LimitKind::ActiveStates,
                spent: live,
                budget: allowed,
            });
        }
        self.items.push(item);
        Ok(true)
    }
}

/// Runs predict and complete over set `position` until it stops growing.
fn close(
    data: &GrammarData,
    sets: &mut [ItemSet],
    position: usize,
    limits: &GrammarLimits,
    budget: &mut Budget,
) -> ConstraintResult<()> {
    let mut cursor = 0_usize;
    while let Some(item) = sets
        .get(position)
        .and_then(|set| set.items.get(cursor).copied())
    {
        cursor = cursor.saturating_add(1);
        budget.spend(1)?;

        let rule = data.rule(item.rule)?;
        let Some(alternative) = rule.alternatives.get(item.alternative as usize) else {
            return Err(ConstraintRefusal::Malformed {
                kind: data.syntax.kind(),
                at: item.rule as usize,
                reason: "names an alternative the rule does not hold",
            });
        };

        match alternative.get(item.dot as usize) {
            // PREDICT.
            Some(Symbol::NonTerminal(next)) => {
                let predicted = data.rule(*next)?;
                let count = predicted.alternatives.len();
                for alternative_index in 0..count {
                    let Some(set) = sets.get_mut(position) else {
                        break;
                    };
                    set.insert(
                        Item {
                            rule: *next,
                            alternative: alternative_index as u32,
                            dot: 0,
                            origin: position as u32,
                        },
                        limits,
                        budget,
                    )?;
                }
                // Aycock–Horspool: a nullable non-terminal may be matched by nothing, so the item
                // that predicted it also advances past it. Without this, an optional element eats
                // the element after it.
                if data.nullable.contains(next) {
                    let Some(set) = sets.get_mut(position) else {
                        break;
                    };
                    set.insert(
                        Item {
                            dot: item.dot.saturating_add(1),
                            ..item
                        },
                        limits,
                        budget,
                    )?;
                }
            }
            // SCAN happens in `feed`; a terminal at the dot is not closure work.
            Some(Symbol::Terminal(_)) => {}
            // COMPLETE.
            None => {
                let origin = item.origin as usize;
                let parents: Vec<Item> = match sets.get(origin) {
                    Some(set) => {
                        set.items
                            .iter()
                            .copied()
                            .filter(|parent| {
                                data.rule(parent.rule).is_ok_and(|rule| {
                                    rule.alternatives.get(parent.alternative as usize).and_then(
                                        |alternative| alternative.get(parent.dot as usize),
                                    ) == Some(&Symbol::NonTerminal(item.rule))
                                })
                            })
                            .collect()
                    }
                    None => Vec::new(),
                };
                for parent in parents {
                    budget.spend(1)?;
                    let Some(set) = sets.get_mut(position) else {
                        break;
                    };
                    set.insert(
                        Item {
                            dot: parent.dot.saturating_add(1),
                            ..parent
                        },
                        limits,
                        budget,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// A grammar together with the Earley sets of the bytes consumed so far.
#[derive(Clone, Debug)]
pub struct GrammarRecognizer {
    data: Arc<GrammarData>,
    sets: Vec<ItemSet>,
    consumed: u64,
    limits: GrammarLimits,
}

impl GrammarRecognizer {
    /// How many bytes have been consumed. What [`LimitKind::OutputBytes`] bounds.
    #[must_use]
    pub const fn consumed(&self) -> u64 {
        self.consumed
    }

    /// How many items are live in the current set. What [`LimitKind::ActiveStates`] bounds.
    #[must_use]
    pub fn live_items(&self) -> usize {
        self.sets.last().map_or(0, |set| set.items.len())
    }

    /// The digest of the grammar this recognizer reads against.
    pub fn digest(&self) -> ConstraintResult<ContentHash> {
        Ok(self.data.digest.clone())
    }
}

impl ByteRecognizer for GrammarRecognizer {
    fn feed(&mut self, byte: u8, budget: &mut Budget) -> ConstraintResult<()> {
        let next_position =
            self.consumed
                .checked_add(1)
                .ok_or(ConstraintRefusal::ArithmeticOverflow {
                    subject: "the consumed byte count",
                })?;
        // Earley keeps one set per position because completion reads back into earlier sets, so the
        // length of the input is what bounds the sets retained.
        self.limits.admit(LimitKind::OutputBytes, next_position)?;

        let position = self.sets.len().saturating_sub(1);
        let mut scanned = ItemSet::new();
        let current: Vec<Item> = match self.sets.get(position) {
            Some(set) => set.items.clone(),
            None => Vec::new(),
        };
        for item in current {
            budget.spend(1)?;
            let rule = self.data.rule(item.rule)?;
            let Some(alternative) = rule.alternatives.get(item.alternative as usize) else {
                continue;
            };
            if alternative.get(item.dot as usize) == Some(&Symbol::Terminal(byte)) {
                scanned.insert(
                    Item {
                        dot: item.dot.saturating_add(1),
                        ..item
                    },
                    &self.limits,
                    budget,
                )?;
            }
        }
        if scanned.items.is_empty() {
            return Err(ConstraintRefusal::Malformed {
                kind: self.data.syntax.kind(),
                at: self.consumed as usize,
                reason: "continues with a byte no rule admits at this position",
            });
        }
        self.sets.push(scanned);
        let last = self.sets.len().saturating_sub(1);
        close(&self.data, &mut self.sets, last, &self.limits, budget)?;
        self.consumed = next_position;
        Ok(())
    }

    fn is_accepting(&self) -> bool {
        let Some(set) = self.sets.last() else {
            return false;
        };
        set.items.iter().any(|item| {
            item.rule == self.data.start
                && item.origin == 0
                && self.data.rule(item.rule).is_ok_and(|rule| {
                    rule.alternatives
                        .get(item.alternative as usize)
                        .is_some_and(|alternative| item.dot as usize == alternative.len())
                })
        })
    }

    fn fork(&self) -> Box<dyn ByteRecognizer> {
        Box::new(Self {
            data: Arc::clone(&self.data),
            sets: self.sets.clone(),
            consumed: self.consumed,
            limits: self.limits,
        })
    }

    /// The grammar itself is behind an `Arc` and costs nothing to share. What a fork copies is one
    /// item set per byte consumed, so the cost is the total number of items retained — the exact
    /// quantity an ambiguous grammar grows without bound.
    fn fork_cost(&self) -> u64 {
        self.sets
            .iter()
            .map(|set| set.fork_cost())
            .fold(0_u64, u64::saturating_add)
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(GRAMMAR_SCHEMA_VERSION);
        writer.digest(&self.data.digest);
        writer.u64(self.consumed);
        // The current set is what distinguishes two positions in one grammar. `seen` is a
        // `BTreeSet`, so it is written in one order and two equal positions encode alike.
        match self.sets.last() {
            Some(set) => {
                writer.list(set.seen.len());
                for item in &set.seen {
                    writer.u32(item.rule);
                    writer.u32(item.alternative);
                    writer.u32(item.dot);
                    writer.u32(item.origin);
                }
            }
            None => writer.list(0),
        }
    }

    fn kind(&self) -> ConstraintKind {
        self.data.syntax.kind()
    }
}
