// =============================================================================
// File: regex.rs
// Description: A hand-written byte-level regular expression engine: a Thompson NFA compiled from a
//              closed syntax and simulated as a set of live states.
// Example: let recognizer = RegexRecognizer::compile("[0-9]{1,3}", &limits)?;
// =============================================================================

//! One of the six constrained forms of chapter 20. It exists here rather than as a dependency
//! because this workspace has two external crates and neither of them is a regular expression
//! engine; and because a constraint engine on the host path of every decode step must be bounded by
//! numbers this tree chose, not by whatever a library does when a pattern is pathological.
//!
//! ## The pattern is anchored at both ends
//!
//! This is the loudest decision in the file. A constrained output must match the **whole** pattern:
//! `[0-9]+` constrains the answer to be digits and nothing else, not to *contain* digits somewhere.
//! An unanchored constraint would allow any prefix and any suffix, which is to say it would
//! constrain nothing. So there is no search: [`RegexRecognizer::is_accepting`] is true exactly when
//! the bytes consumed so far are a whole match, and a byte that no live state can take is a
//! refusal. A leading `^` and a trailing `$` are accepted and mean nothing, because a caller who
//! writes them means the same thing this engine already does; anywhere else they are refused rather
//! than silently treated as literals.
//!
//! ## Why a Thompson NFA and a subset simulation
//!
//! Backtracking is where regular expression engines become a denial of service: `(a+)+b` against a
//! run of `a`s is exponential in a backtracking engine and linear here. A Thompson construction has
//! no backtracking at all — the live state set is advanced once per byte — so the work done per
//! byte is bounded by the number of states, and the number of states is bounded at compile time by
//! [`LimitKind::Symbols`]. That is the whole reason the construction is this one and not the easy
//! recursive one.
//!
//! Captures are not part of the contract. A group is a grouping; a constraint asks whether a byte
//! string is admissible, and nothing in this crate reads a submatch.
//!
//! ## What is refused, and when
//!
//! A pattern whose accept state is unreachable — an empty class `[]`, a negated class covering
//! every byte, a bounded repetition of something impossible — is
//! [`ConstraintRefusal::Unsatisfiable`] at **compile** time, before a token exists. That is the
//! card's rule that an unsatisfiable constraint is an error rather than a half-emitted answer.

use crate::constraint::{ByteRecognizer, ConstraintKind};
use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::limits::{Budget, GrammarLimits, LimitKind};
use std::collections::BTreeSet;
use std::sync::Arc;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the compiled-pattern encoding. Part of every pattern digest.
pub const REGEX_PROGRAM_SCHEMA_VERSION: u32 = 1;

const KIND: ConstraintKind = ConstraintKind::Regex;

// ---- byte classes --------------------------------------------------------------------------

/// A set of bytes, as a 256-bit map.
///
/// Every atom of a pattern is one of these, including a literal byte. One representation rather
/// than a literal arm and a class arm means the simulation has one transition rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
struct ByteClass {
    words: [u64; 4],
}

impl ByteClass {
    const fn empty() -> Self {
        Self { words: [0; 4] }
    }

    fn insert(&mut self, byte: u8) {
        let word = (byte >> 6) as usize;
        let bit = 1_u64 << (byte & 63);
        if let Some(slot) = self.words.get_mut(word) {
            *slot |= bit;
        }
    }

    fn insert_range(&mut self, from: u8, to: u8) {
        let mut byte = from;
        loop {
            self.insert(byte);
            if byte == to {
                break;
            }
            byte = byte.saturating_add(1);
        }
    }

    fn contains(&self, byte: u8) -> bool {
        let word = (byte >> 6) as usize;
        let bit = 1_u64 << (byte & 63);
        self.words.get(word).is_some_and(|slot| slot & bit != 0)
    }

    fn negate(&mut self) {
        for word in &mut self.words {
            *word = !*word;
        }
    }

    fn is_empty(&self) -> bool {
        self.words.iter().all(|word| *word == 0)
    }

    /// The digits `0-9`.
    fn digits() -> Self {
        let mut class = Self::empty();
        class.insert_range(b'0', b'9');
        class
    }

    /// The word bytes `0-9A-Za-z_`.
    fn word() -> Self {
        let mut class = Self::digits();
        class.insert_range(b'A', b'Z');
        class.insert_range(b'a', b'z');
        class.insert(b'_');
        class
    }

    /// The whitespace bytes ` \t\n\r` plus vertical tab and form feed.
    fn whitespace() -> Self {
        let mut class = Self::empty();
        for byte in [b' ', b'\t', b'\n', b'\r', 0x0b, 0x0c] {
            class.insert(byte);
        }
        class
    }

    /// Every byte except `\n`, which is what `.` means here.
    fn dot() -> Self {
        let mut class = Self::empty();
        class.insert_range(0, 255);
        let word = (b'\n' >> 6) as usize;
        let bit = 1_u64 << (b'\n' & 63);
        if let Some(slot) = class.words.get_mut(word) {
            *slot &= !bit;
        }
        class
    }

    fn of_byte(byte: u8) -> Self {
        let mut class = Self::empty();
        class.insert(byte);
        class
    }

    fn union(&mut self, other: &Self) {
        for (slot, mate) in self.words.iter_mut().zip(other.words.iter()) {
            *slot |= *mate;
        }
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        for word in &self.words {
            writer.u64(*word);
        }
    }
}

// ---- the syntax tree -----------------------------------------------------------------------

/// The closed set of things a pattern can be.
///
/// Anything a caller writes that is not one of these is [`ConstraintRefusal::Malformed`] with the
/// byte offset where reading stopped. There is no "unknown construct, treat as a literal" arm: a
/// pattern whose meaning this build guesses is a constraint the client does not have.
#[derive(Clone, Debug)]
enum Node {
    /// Matches the empty string. What an empty alternative branch is.
    Empty,
    /// An exact byte sequence: one literal character, which may be several bytes of UTF-8.
    Bytes(Vec<u8>),
    /// One byte from a set.
    Class(ByteClass),
    Concat(Vec<Node>),
    Alternate(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        /// `None` is unbounded.
        max: Option<u32>,
    },
}

// ---- the compiled program ------------------------------------------------------------------

/// One state of the Thompson NFA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Two epsilon edges.
    Split(usize, usize),
    /// One byte edge.
    Byte { class: ByteClass, next: usize },
    /// The end of the pattern.
    Accept,
}

/// A compiled pattern: the states, where a match starts, and where it ends.
///
/// Shared behind an [`Arc`] because [`ByteRecognizer::fork`] is called once per candidate token per
/// mask, and a mask over a real vocabulary is tens of thousands of forks. What a fork copies is the
/// live state set and nothing else.
#[derive(Debug)]
struct Program {
    states: Vec<State>,
    start: usize,
    accept: usize,
    digest: ContentHash,
}

impl Program {
    fn state(&self, index: usize) -> ConstraintResult<State> {
        self.states
            .get(index)
            .copied()
            .ok_or(ConstraintRefusal::Malformed {
                kind: KIND,
                at: index,
                reason: "names a compiled state that does not exist",
            })
    }
}

/// Builds the NFA from the syntax tree.
struct Builder<'limits> {
    states: Vec<State>,
    limits: &'limits GrammarLimits,
}

impl Builder<'_> {
    fn push(&mut self, state: State) -> ConstraintResult<usize> {
        let after = (self.states.len() as u64).checked_add(1).ok_or(
            ConstraintRefusal::ArithmeticOverflow {
                subject: "the compiled state count",
            },
        )?;
        self.limits.admit(LimitKind::Symbols, after)?;
        self.states.push(state);
        Ok(self.states.len().saturating_sub(1))
    }

    /// Emits `node` so that every path through it continues at `next`, and answers the state the
    /// node starts at.
    ///
    /// Compiling right-to-left with a known continuation is what removes the patch list a Thompson
    /// construction usually needs: there is no state with an unfilled edge at any point, so there
    /// is no way to leave one unfilled.
    fn emit(&mut self, node: &Node, next: usize) -> ConstraintResult<usize> {
        match node {
            Node::Empty => Ok(next),
            Node::Bytes(bytes) => {
                let mut current = next;
                for byte in bytes.iter().rev() {
                    current = self.push(State::Byte {
                        class: ByteClass::of_byte(*byte),
                        next: current,
                    })?;
                }
                Ok(current)
            }
            Node::Class(class) => self.push(State::Byte {
                class: *class,
                next,
            }),
            Node::Concat(parts) => {
                let mut current = next;
                for part in parts.iter().rev() {
                    current = self.emit(part, current)?;
                }
                Ok(current)
            }
            Node::Alternate(branches) => {
                let mut current: Option<usize> = None;
                for branch in branches.iter().rev() {
                    let start = self.emit(branch, next)?;
                    current = Some(match current {
                        None => start,
                        Some(rest) => self.push(State::Split(start, rest))?,
                    });
                }
                Ok(current.unwrap_or(next))
            }
            Node::Repeat { node, min, max } => self.emit_repeat(node, *min, *max, next),
        }
    }

    fn emit_repeat(
        &mut self,
        node: &Node,
        min: u32,
        max: Option<u32>,
        next: usize,
    ) -> ConstraintResult<usize> {
        // The tail: what follows the mandatory copies.
        let mut current = match max {
            // Unbounded: a split that either enters the body again or leaves.
            None => {
                let split = self.push(State::Split(0, 0))?;
                let body = self.emit(node, split)?;
                if let Some(slot) = self.states.get_mut(split) {
                    *slot = State::Split(body, next);
                }
                split
            }
            Some(maximum) => {
                // `maximum - min` optional copies, built innermost first. Each one is a split that
                // either takes another copy or leaves for good.
                let optional = maximum.saturating_sub(min);
                let mut tail = next;
                for _ in 0..optional {
                    let body = self.emit(node, tail)?;
                    tail = self.push(State::Split(body, next))?;
                }
                tail
            }
        };
        // The mandatory copies, right to left.
        for _ in 0..min {
            current = self.emit(node, current)?;
        }
        Ok(current)
    }
}

// ---- the pattern parser --------------------------------------------------------------------

struct PatternParser<'limits> {
    /// The pattern as `(byte offset, character)`, so a refusal can name a byte offset while the
    /// parser works in characters.
    chars: Vec<(usize, char)>,
    at: usize,
    end: usize,
    limits: &'limits GrammarLimits,
    depth: u64,
}

impl PatternParser<'_> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).map(|(_, character)| *character)
    }

    fn peek_at(&self, ahead: usize) -> Option<char> {
        self.chars
            .get(self.at.saturating_add(ahead))
            .map(|(_, character)| *character)
    }

    fn offset(&self) -> usize {
        self.chars
            .get(self.at)
            .map_or(self.end, |(offset, _)| *offset)
    }

    fn bump(&mut self) -> Option<char> {
        let character = self.peek();
        if character.is_some() {
            self.at = self.at.saturating_add(1);
        }
        character
    }

    fn malformed<T>(&self, reason: &'static str) -> ConstraintResult<T> {
        Err(ConstraintRefusal::Malformed {
            kind: KIND,
            at: self.offset(),
            reason,
        })
    }

    fn alternation(&mut self) -> ConstraintResult<Node> {
        let mut branches = vec![self.concatenation()?];
        while self.peek() == Some('|') {
            self.bump();
            branches.push(self.concatenation()?);
        }
        if branches.len() == 1 {
            branches.pop().map_or_else(|| Ok(Node::Empty), Ok)
        } else {
            Ok(Node::Alternate(branches))
        }
    }

    fn concatenation(&mut self) -> ConstraintResult<Node> {
        let mut parts = Vec::new();
        while let Some(character) = self.peek() {
            if character == '|' || character == ')' {
                break;
            }
            parts.push(self.quantified()?);
        }
        match parts.len() {
            0 => Ok(Node::Empty),
            1 => parts.pop().map_or_else(|| Ok(Node::Empty), Ok),
            _ => Ok(Node::Concat(parts)),
        }
    }

    fn quantified(&mut self) -> ConstraintResult<Node> {
        let mut node = self.atom()?;
        loop {
            match self.peek() {
                Some('*') => {
                    self.bump();
                    node = Node::Repeat {
                        node: Box::new(node),
                        min: 0,
                        max: None,
                    };
                }
                Some('+') => {
                    self.bump();
                    node = Node::Repeat {
                        node: Box::new(node),
                        min: 1,
                        max: None,
                    };
                }
                Some('?') => {
                    self.bump();
                    node = Node::Repeat {
                        node: Box::new(node),
                        min: 0,
                        max: Some(1),
                    };
                }
                Some('{') => {
                    let (min, max) = self.bounded_repetition()?;
                    node = Node::Repeat {
                        node: Box::new(node),
                        min,
                        max,
                    };
                }
                _ => break,
            }
        }
        Ok(node)
    }

    /// `{n}`, `{n,}` or `{n,m}`, with both counts bounded before anything is expanded.
    fn bounded_repetition(&mut self) -> ConstraintResult<(u32, Option<u32>)> {
        self.bump();
        let min = self.repetition_count()?;
        let max = match self.peek() {
            Some('}') => {
                self.bump();
                Some(min)
            }
            Some(',') => {
                self.bump();
                if self.peek() == Some('}') {
                    self.bump();
                    None
                } else {
                    let maximum = self.repetition_count()?;
                    if self.bump() != Some('}') {
                        return self.malformed("opens a bounded repetition it does not close");
                    }
                    if maximum < min {
                        return self.malformed(
                            "names a bounded repetition whose maximum is below its minimum",
                        );
                    }
                    Some(maximum)
                }
            }
            _ => return self.malformed("opens a bounded repetition it does not close"),
        };
        Ok((min, max))
    }

    /// One repetition count, checked against [`LimitKind::RepetitionCount`] **before** it is used
    /// to expand anything.
    fn repetition_count(&mut self) -> ConstraintResult<u32> {
        let allowed = self.limits.allowance(LimitKind::RepetitionCount);
        let mut digits = 0_u32;
        let mut value = 0_u64;
        while let Some(character) = self.peek() {
            let Some(digit) = character.to_digit(10) else {
                break;
            };
            self.bump();
            digits = digits.saturating_add(1);
            value = value
                .checked_mul(10)
                .and_then(|scaled| scaled.checked_add(u64::from(digit)))
                .ok_or(ConstraintRefusal::ArithmeticOverflow {
                    subject: "a bounded repetition count",
                })?;
            if value > allowed {
                return Err(ConstraintRefusal::LimitExceeded {
                    limit: LimitKind::RepetitionCount,
                    requested: value,
                    allowed,
                });
            }
        }
        if digits == 0 {
            return self.malformed("opens a bounded repetition with no count");
        }
        u32::try_from(value).map_err(|_| ConstraintRefusal::ArithmeticOverflow {
            subject: "a bounded repetition count",
        })
    }

    fn atom(&mut self) -> ConstraintResult<Node> {
        let Some(character) = self.peek() else {
            return self.malformed("ends where an expression was expected");
        };
        match character {
            '(' => {
                self.bump();
                self.depth = self.depth.saturating_add(1);
                self.limits.admit(LimitKind::NestingDepth, self.depth)?;
                let inner = self.alternation()?;
                if self.bump() != Some(')') {
                    return self.malformed("opens a group it does not close");
                }
                self.depth = self.depth.saturating_sub(1);
                Ok(inner)
            }
            ')' => self.malformed("closes a group that was not opened"),
            '[' => {
                self.bump();
                Ok(Node::Class(self.character_class()?))
            }
            ']' => self.malformed("closes a character class that was not opened"),
            '.' => {
                self.bump();
                Ok(Node::Class(ByteClass::dot()))
            }
            '\\' => {
                self.bump();
                self.escape()
            }
            '*' | '+' | '?' => self.malformed("applies a quantifier to nothing"),
            '{' => self.malformed("applies a bounded repetition to nothing"),
            '^' => self.malformed(
                "anchors in the middle of a pattern, and a constrained pattern is always anchored \
                 at both ends",
            ),
            '$' => self.malformed(
                "anchors in the middle of a pattern, and a constrained pattern is always anchored \
                 at both ends",
            ),
            literal => {
                self.bump();
                let mut buffer = [0_u8; 4];
                Ok(Node::Bytes(
                    literal.encode_utf8(&mut buffer).as_bytes().to_vec(),
                ))
            }
        }
    }

    /// `[abc]`, `[a-z]`, `[^...]`, and — deliberately — `[]` as the empty class.
    ///
    /// POSIX reads `]` immediately after `[` as a literal `]`. This engine reads it as an empty
    /// class instead, because an empty class is the clearest way to write a pattern nothing
    /// matches, and a pattern nothing matches is exactly what the compile-time satisfiability check
    /// exists to catch. A literal `]` is written `\]`.
    fn character_class(&mut self) -> ConstraintResult<ByteClass> {
        let negated = self.peek() == Some('^');
        if negated {
            self.bump();
        }
        let mut class = ByteClass::empty();
        let mut closed = false;
        while let Some(character) = self.peek() {
            if character == ']' {
                self.bump();
                closed = true;
                break;
            }
            let low = self.class_member()?;
            match low {
                ClassMember::Set(set) => class.union(&set),
                ClassMember::Byte(byte) => {
                    // A `-` between two single bytes is a range; a `-` before `]` is a literal.
                    if self.peek() == Some('-') && self.peek_at(1) != Some(']') {
                        self.bump();
                        let ClassMember::Byte(high) = self.class_member()? else {
                            return self.malformed(
                                "ends a character range with a class escape rather than a character",
                            );
                        };
                        if high < byte {
                            return self.malformed("names a character range that runs backwards");
                        }
                        class.insert_range(byte, high);
                    } else {
                        class.insert(byte);
                    }
                }
            }
        }
        if !closed {
            return self.malformed("opens a character class it does not close");
        }
        if negated {
            class.negate();
        }
        Ok(class)
    }

    fn class_member(&mut self) -> ConstraintResult<ClassMember> {
        let Some(character) = self.bump() else {
            return self.malformed("opens a character class it does not close");
        };
        if character == '\\' {
            return match self.escape()? {
                Node::Bytes(bytes) => match bytes.as_slice() {
                    [byte] => Ok(ClassMember::Byte(*byte)),
                    _ => self.malformed(
                        "puts a multi-byte character in a character class, which matches one byte",
                    ),
                },
                Node::Class(class) => Ok(ClassMember::Set(class)),
                Node::Empty | Node::Concat(_) | Node::Alternate(_) | Node::Repeat { .. } => self
                    .malformed("puts an expression in a character class, which holds bytes only"),
            };
        }
        if !character.is_ascii() {
            return self.malformed(
                "puts a non-ASCII character in a character class, which matches one byte; write \
                 the byte with \\xNN",
            );
        }
        Ok(ClassMember::Byte(character as u8))
    }

    /// The closed set of escapes.
    ///
    /// The same set inside and outside a character class: [`Self::class_member`] decides what a
    /// class may do with the node, so there is one escape table rather than two that would have to
    /// be kept in agreement.
    fn escape(&mut self) -> ConstraintResult<Node> {
        let Some(character) = self.bump() else {
            return self.malformed("ends with a backslash that escapes nothing");
        };
        let node = match character {
            'd' => Node::Class(ByteClass::digits()),
            'D' => {
                let mut class = ByteClass::digits();
                class.negate();
                Node::Class(class)
            }
            'w' => Node::Class(ByteClass::word()),
            'W' => {
                let mut class = ByteClass::word();
                class.negate();
                Node::Class(class)
            }
            's' => Node::Class(ByteClass::whitespace()),
            'S' => {
                let mut class = ByteClass::whitespace();
                class.negate();
                Node::Class(class)
            }
            'n' => Node::Bytes(vec![b'\n']),
            'r' => Node::Bytes(vec![b'\r']),
            't' => Node::Bytes(vec![b'\t']),
            'x' => Node::Bytes(vec![self.hex_byte()?]),
            '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$'
            | '-' | '/' | '"' | '\'' => {
                let mut buffer = [0_u8; 4];
                Node::Bytes(character.encode_utf8(&mut buffer).as_bytes().to_vec())
            }
            _ => {
                return self.malformed(
                    "uses an escape this engine does not define, and an undefined escape is not \
                     read as the character it precedes",
                );
            }
        };
        Ok(node)
    }

    fn hex_byte(&mut self) -> ConstraintResult<u8> {
        let mut value = 0_u32;
        for _ in 0..2 {
            let Some(character) = self.bump() else {
                return self.malformed("ends a \\xNN escape before its two hexadecimal digits");
            };
            let Some(digit) = character.to_digit(16) else {
                return self
                    .malformed("spells a \\xNN escape with a character that is not hexadecimal");
            };
            value = value.saturating_mul(16).saturating_add(digit);
        }
        u8::try_from(value).map_err(|_| ConstraintRefusal::ArithmeticOverflow {
            subject: "a \\xNN escape",
        })
    }
}

/// What one member of a character class is.
enum ClassMember {
    Byte(u8),
    Set(ByteClass),
}

// ---- the recognizer ------------------------------------------------------------------------

/// A compiled pattern together with the states a partial match is currently in.
#[derive(Clone, Debug)]
pub struct RegexRecognizer {
    program: Arc<Program>,
    live: BTreeSet<usize>,
    limits: GrammarLimits,
}

impl RegexRecognizer {
    /// Compiles a pattern, refusing one no string matches.
    ///
    /// The length is checked before the pattern is read, the nesting depth while it is read, the
    /// state count as the NFA is built, and the reachability of the accept state once it is. All
    /// four happen before a single token is masked.
    pub fn compile(pattern: &str, limits: &GrammarLimits) -> ConstraintResult<Self> {
        limits.admit(LimitKind::SourceBytes, pattern.len() as u64)?;

        // A leading `^` and a trailing `$` say what this engine already does. Anywhere else they
        // are refused by `PatternParser::atom`.
        let body = pattern.strip_prefix('^').unwrap_or(pattern);
        let body = body.strip_suffix('$').unwrap_or(body);

        let mut parser = PatternParser {
            chars: body.char_indices().collect(),
            at: 0,
            end: body.len(),
            limits,
            depth: 0,
        };
        let node = parser.alternation()?;
        if parser.at < parser.chars.len() {
            return parser.malformed("has text after the end of the expression");
        }

        let mut builder = Builder {
            states: Vec::new(),
            limits,
        };
        let accept = builder.push(State::Accept)?;
        let start = builder.emit(&node, accept)?;
        let states = builder.states;

        let digest = Self::digest_program(&states, start, accept)?;
        let program = Program {
            states,
            start,
            accept,
            digest,
        };
        if !Self::accept_is_reachable(&program)? {
            return Err(ConstraintRefusal::Unsatisfiable {
                kind: KIND,
                reason: "compiles to a machine whose accepting state no byte string can reach",
            });
        }
        let mut live = BTreeSet::new();
        let mut budget = limits.budget(LimitKind::RecognizerSteps);
        Self::close(
            &program,
            [program.start].into_iter(),
            &mut live,
            &mut budget,
        )?;
        Ok(Self {
            program: Arc::new(program),
            live,
            limits: *limits,
        })
    }

    /// The digest of the compiled pattern.
    ///
    /// Of the compiled program rather than of the source text: two spellings of one pattern are one
    /// constraint, and a cache keyed on this must not hold two entries for them.
    pub fn digest(&self) -> ConstraintResult<ContentHash> {
        Ok(self.program.digest.clone())
    }

    /// How many states are live. What [`LimitKind::ActiveStates`] bounds.
    #[must_use]
    pub fn live_states(&self) -> usize {
        self.live.len()
    }

    fn digest_program(
        states: &[State],
        start: usize,
        accept: usize,
    ) -> ConstraintResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(REGEX_PROGRAM_SCHEMA_VERSION);
        writer.u64(start as u64);
        writer.u64(accept as u64);
        writer.list(states.len());
        for state in states {
            match state {
                State::Split(left, right) => {
                    writer.u32(0);
                    writer.u64(*left as u64);
                    writer.u64(*right as u64);
                }
                State::Byte { class, next } => {
                    writer.u32(1);
                    class.write_canonical(&mut writer);
                    writer.u64(*next as u64);
                }
                State::Accept => writer.u32(2),
            }
        }
        let domain = SchemaId::new(
            "structured-output-regex-program",
            REGEX_PROGRAM_SCHEMA_VERSION,
        )?;
        Ok(writer.hash(domain)?)
    }

    /// Whether any byte string reaches the accept state.
    ///
    /// A plain reachability walk over both edge kinds, where a byte edge counts only if its class
    /// holds at least one byte. An empty class is a wall, which is what makes `[]` and a negated
    /// class covering every byte unsatisfiable rather than merely unmatchable at run time.
    fn accept_is_reachable(program: &Program) -> ConstraintResult<bool> {
        let mut seen = BTreeSet::new();
        let mut queue = vec![program.start];
        while let Some(index) = queue.pop() {
            if !seen.insert(index) {
                continue;
            }
            if index == program.accept {
                return Ok(true);
            }
            match program.state(index)? {
                State::Split(left, right) => {
                    queue.push(left);
                    queue.push(right);
                }
                State::Byte { class, next } => {
                    if !class.is_empty() {
                        queue.push(next);
                    }
                }
                State::Accept => return Ok(true),
            }
        }
        Ok(false)
    }

    /// Adds the epsilon closure of `seeds` to `live`, spending a step per state examined.
    fn close(
        program: &Program,
        seeds: impl Iterator<Item = usize>,
        live: &mut BTreeSet<usize>,
        budget: &mut Budget,
    ) -> ConstraintResult<()> {
        let mut queue: Vec<usize> = seeds.collect();
        while let Some(index) = queue.pop() {
            budget.spend(1)?;
            if !live.insert(index) {
                continue;
            }
            match program.state(index)? {
                State::Split(left, right) => {
                    queue.push(left);
                    queue.push(right);
                }
                State::Byte { .. } | State::Accept => {}
            }
        }
        Ok(())
    }
}

impl ByteRecognizer for RegexRecognizer {
    fn feed(&mut self, byte: u8, budget: &mut Budget) -> ConstraintResult<()> {
        let allowed = self.limits.allowance(LimitKind::ActiveStates);
        let mut seeds = Vec::new();
        for index in &self.live {
            budget.spend(1)?;
            if let State::Byte { class, next } = self.program.state(*index)?
                && class.contains(byte)
            {
                seeds.push(next);
                if seeds.len() as u64 > allowed {
                    return Err(ConstraintRefusal::BudgetExhausted {
                        limit: LimitKind::ActiveStates,
                        spent: seeds.len() as u64,
                        budget: allowed,
                    });
                }
            }
        }
        if seeds.is_empty() {
            return Err(ConstraintRefusal::Malformed {
                kind: KIND,
                at: 0,
                reason: "continues with a byte the pattern does not admit at this position",
            });
        }
        let mut live = BTreeSet::new();
        Self::close(&self.program, seeds.into_iter(), &mut live, budget)?;
        if live.len() as u64 > allowed {
            return Err(ConstraintRefusal::BudgetExhausted {
                limit: LimitKind::ActiveStates,
                spent: live.len() as u64,
                budget: allowed,
            });
        }
        self.live = live;
        Ok(())
    }

    fn is_accepting(&self) -> bool {
        self.live.contains(&self.program.accept)
    }

    fn fork(&self) -> Box<dyn ByteRecognizer> {
        Box::new(Self {
            program: Arc::clone(&self.program),
            live: self.live.clone(),
            limits: self.limits,
        })
    }

    /// The compiled program is shared behind an `Arc`; the live state set is what a fork copies,
    /// and it is bounded by [`LimitKind::ActiveStates`].
    fn fork_cost(&self) -> u64 {
        self.live.len() as u64
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(REGEX_PROGRAM_SCHEMA_VERSION);
        writer.digest(&self.program.digest);
        // The live set is what distinguishes two positions in one pattern. It is a `BTreeSet`, so
        // it is written in one order and two equal positions encode alike.
        writer.list(self.live.len());
        for index in &self.live {
            writer.u64(*index as u64);
        }
    }

    fn kind(&self) -> ConstraintKind {
        KIND
    }
}
