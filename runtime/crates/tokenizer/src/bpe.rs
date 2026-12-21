// =============================================================================
// File: bpe.rs
// Description: Byte-level byte-pair encoding with the pre-tokenizer Qwen's own metadata names.
// Example: bpe::encode(&vocabulary, "Zażółć", QwenPreTokenizer::Qwen35, MergeRule::Listed, &mut tokens)
// =============================================================================

//! Byte-level BPE in three steps, in this order and no other: split the text where the model's
//! pre-tokenizer splits it, re-spell every byte of each piece in the 256-character alphabet the
//! vocabulary is written in, then merge pairs in the order the model's merge list ranks them.
//!
//! The split is the part that is easy to get subtly wrong and impossible to notice: a pre-tokenizer
//! that breaks `1234` into `123`+`4` instead of four single digits produces a valid-looking token
//! sequence that the model has never seen. So the split here is the model's own — `tokenizer.ggml.pre`
//! names it, an unrecognised name is refused, and the boundaries are compared against an external
//! reference in `evidence/TF-P02-033/`.

use crate::error::TokenizerError;
use crate::unicode_class::{UnicodeClass, class_of, is_pre_tokenizer_whitespace};
use crate::vocabulary::Vocabulary;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::Range;

/// The byte-level alphabet: the printable character one raw byte is written as.
///
/// Bytes that are printable ASCII, or printable Latin-1, stand for themselves; the sixty-eight that
/// are neither are lifted into U+0100 and up, in byte order, so that a vocabulary never has to hold
/// a control character or a raw space.
pub(crate) fn byte_to_alphabet(byte: u8) -> char {
    let value = if is_direct(byte) {
        u32::from(byte)
    } else {
        256 + indirect_rank(byte)
    };
    match char::from_u32(value) {
        Some(character) => character,
        // Unreachable with a proof rather than a guess: `value` is at most 256 + 67 = 323, and
        // every value below the first surrogate at 0xD800 is a Unicode scalar value.
        None => unreachable!("{value} is below the first surrogate and is always a scalar value"),
    }
}

/// The raw byte a byte-level alphabet character stands for, or `None` if it stands for no byte.
pub(crate) fn alphabet_to_byte(character: char) -> Option<u8> {
    let value = character as u32;
    if value < 256 {
        let byte = value as u8;
        return is_direct(byte).then_some(byte);
    }
    match value.checked_sub(256)? {
        rank @ 0..=32 => Some(rank as u8),
        rank @ 33..=66 => Some(0x7F + (rank - 33) as u8),
        67 => Some(0xAD),
        _ => None,
    }
}

const fn is_direct(byte: u8) -> bool {
    matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// How many indirect bytes come before this one, which is the offset it takes above U+0100.
fn indirect_rank(byte: u8) -> u32 {
    match byte {
        0x00..=0x20 => byte as u32,
        0x7F..=0xA0 => 33 + (byte as u32 - 0x7F),
        0xAD => 67,
        _ => unreachable!("every byte outside 0x00..=0x20, 0x7F..=0xA0 and 0xAD is direct"),
    }
}

/// **Which of the two Qwen pre-tokenizers splits the text**, named by `tokenizer.ggml.pre`.
///
/// They differ in one class: Qwen 3.5's (`qwen35`) treats a combining mark as part of a word, both
/// in the letter run and by excluding it from the punctuation run; Qwen 2's (`qwen2`, which Qwen3
/// models declare) does not, so a mark is punctuation there. Everything else — the contractions,
/// one digit at a time, the line-break and whitespace rules — is the same pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QwenPreTokenizer {
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    Qwen2,
    /// The same with `[\p{L}\p{M}]+` for the word run and `[^\s\p{L}\p{M}\p{N}]+` for the
    /// punctuation run.
    Qwen35,
    /// **Llama 3's** (`llama-bpe`, Nemotron's tokenizer, TF-P02-079 slice 4): Qwen 2's pattern with
    /// `\p{N}{1,3}` for the number run — digits are taken up to three at a time, not one.
    Llama3,
    /// **GPT-2's** (`gpt2` + `olmo`, OLMoE, ADR-0066): `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    /// with the contractions in lower case only and a number run of any length.
    Gpt2,
    /// **GPT-4o's** (`inkling2`, Muse Glimmer, ADR-0016 amendment of 2026-12-19), the release's `tokenizer.json`:
    /// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|`
    /// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|`
    /// `\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`: a word is a run of capitals then of small
    /// letters (a caseless letter or a mark either), its contraction kept with it. llama.cpp gives case to ASCII letters
    /// alone here (its `tekken_words_c`); this walks every letter's case, as the release's tokenizer does.
    Gpt4o,
    /// Tekken v15 excludes contraction suffixes and aligns number triples to the right.
    TekkenNum3,
}

/// **How a pre-tokenized word's symbols are joined.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MergeRule {
    /// By the model's merge list, every word merged by rank (`qwen35`, `qwen2`, `llama-bpe`, `olmo`).
    Listed,
    /// **tiktoken's rule** (`qwen4`: Qwen4-35B-A3B's `tiktoken.model` ranks, whether a release's rank file or
    /// llama.cpp's GGUF of it, whose tokens are the ranks in order): a word whose whole spelling is an ordinary token is
    /// that token; any other word joins, again and again, the adjacent pair whose joined spelling is the ordinary token
    /// of the lowest id (a token's id is its rank), the leftmost on a tie (`tiktoken`'s `byte_pair_merge`). The merge
    /// list is not read: a list of one split a token is not the rule (the release's ranks reach 29 of 1,356,033 pieces
    /// differently through it, `evidence/TF-P02-140/qwen4-tiktoken-door-20261210.md`).
    Joined,
}

/// Encodes one raw-text fragment, appending its tokens.
pub(crate) fn encode(
    vocabulary: &Vocabulary,
    text: &str,
    pre_tokenizer: QwenPreTokenizer,
    rule: MergeRule,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    let codepoints: Vec<char> = text.chars().collect();
    let mut start = 0usize;
    let lengths = match pre_tokenizer {
        QwenPreTokenizer::Gpt2 => pre_tokenize_gpt2(&codepoints),
        QwenPreTokenizer::Gpt4o | QwenPreTokenizer::TekkenNum3 => {
            pre_tokenize_cased(&codepoints, pre_tokenizer)
        }
        _ => pre_tokenize_qwen(&codepoints, pre_tokenizer),
    };
    let mut merge = RankMerge::new();
    let mut spelled = String::new();
    for length in lengths {
        let word = &codepoints[start..start + length];
        start += length;
        encode_word(vocabulary, word, rule, &mut merge, &mut spelled, output)?;
    }
    Ok(())
}

/// Encodes one pre-tokenized word; `merge` and `spelled` are scratch kept between words.
fn encode_word(
    vocabulary: &Vocabulary,
    word: &[char],
    rule: MergeRule,
    merge: &mut RankMerge,
    spelled: &mut String,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    spelled.clear();
    let mut utf8 = [0u8; 4];
    for character in word {
        for byte in character.encode_utf8(&mut utf8).as_bytes() {
            spelled.push(byte_to_alphabet(*byte));
        }
    }
    match rule {
        MergeRule::Listed => merge.merge(vocabulary, spelled),
        MergeRule::Joined => {
            if let Some(token) = ordinary_token(vocabulary, spelled.as_bytes()) {
                output.push(token);
                return Ok(());
            }
            merge.join(vocabulary, spelled);
        }
    }

    for (range, spelling) in merge.pieces() {
        if let Some(token) = spelling.filter(|spelling| vocabulary.is_token(*spelling)) {
            output.push(token);
            continue;
        }
        // A piece with no token is spelled out one alphabet character at a time. Every one of the
        // 256 alphabet characters is a token in a byte-level vocabulary; one that is not is a hole
        // in the model's own vocabulary, and a hole is refused rather than dropped.
        for character in spelled[range].chars() {
            match vocabulary
                .char_spelling(character)
                .filter(|spelling| vocabulary.is_token(*spelling))
            {
                Some(token) => output.push(token),
                None => {
                    let byte =
                        alphabet_to_byte(character).ok_or(TokenizerError::MalformedSource(
                            "a byte-level piece carries a character outside the 256-byte alphabet",
                        ))?;
                    return Err(TokenizerError::ByteWithoutFallback(byte));
                }
            }
        }
    }
    Ok(())
}

/// Merges adjacent symbols of one word in the order the model's merge list ranks them, until no
/// ranked pair is left.
///
/// The one merge loop for every rank-merging algorithm: the byte-level models run it over their
/// alphabet spelling, `gemma4` over its own escaped text. What the surviving symbols turn into —
/// alphabet characters or `<0xNN>` byte tokens — is the caller's, because that is where the two
/// differ. Each symbol carries its spelling id ([`Vocabulary::char_spelling`] for a character, a
/// rule's [`crate::vocabulary::Merge::merged`] for a merge), so a pair is looked up by two
/// integers and no text is built or hashed. The symbols, their spellings and the queue are kept
/// between words, so a fragment's words share one allocation.
pub(crate) struct RankMerge {
    symbols: Symbols,
    /// Each symbol's spelling, `None` for a character neither a token nor a merge rule spells: no
    /// rule can join it.
    spellings: Vec<Option<u32>>,
    queue: BinaryHeap<Bigram>,
}

impl RankMerge {
    pub(crate) fn new() -> Self {
        Self {
            symbols: Symbols::new(),
            spellings: Vec::new(),
            queue: BinaryHeap::new(),
        }
    }

    /// Merges `word`, one symbol per character to begin with.
    pub(crate) fn merge(&mut self, vocabulary: &Vocabulary, word: &str) {
        self.symbols.refill_over_characters(word);
        self.spellings.clear();
        self.spellings.extend(
            word.chars()
                .map(|character| vocabulary.char_spelling(character)),
        );
        self.queue.clear();
        for index in 1..self.symbols.len() {
            self.push_bigram(vocabulary, index - 1, index);
        }

        while let Some(bigram) = self.queue.pop() {
            let left = self.symbols.length(bigram.left);
            let right = self.symbols.length(bigram.right);
            // A pair one of whose symbols has since merged with another neighbour is stale: a
            // symbol only grows, so its length no longer adds up to the pair's.
            if left == 0 || right == 0 || left + right != bigram.size {
                continue;
            }
            self.symbols.merge(bigram.left, bigram.right);
            self.spellings[bigram.left] = Some(bigram.merged);
            if let Some(previous) = self.symbols.previous(bigram.left) {
                self.push_bigram(vocabulary, previous, bigram.left);
            }
            if let Some(next) = self.symbols.next(bigram.left) {
                self.push_bigram(vocabulary, bigram.left, next);
            }
        }
    }

    /// Joins `word` by tiktoken's rule ([`MergeRule::Joined`]), one symbol per character to begin with.
    ///
    /// The same queue as [`Self::merge`], ranked by the id of the ordinary token a pair's joined spelling is: a pair
    /// whose symbol has since grown is stale (its lengths no longer add up) and is skipped; ties go to the leftmost.
    pub(crate) fn join(&mut self, vocabulary: &Vocabulary, word: &str) {
        self.symbols.refill_over_characters(word);
        self.spellings.clear();
        self.spellings.extend(
            word.chars()
                .map(|character| vocabulary.char_spelling(character)),
        );
        self.queue.clear();
        for index in 1..self.symbols.len() {
            self.push_joined(vocabulary, word, index - 1, index);
        }
        while let Some(bigram) = self.queue.pop() {
            let left = self.symbols.length(bigram.left);
            let right = self.symbols.length(bigram.right);
            if left == 0 || right == 0 || left + right != bigram.size {
                continue;
            }
            self.symbols.merge(bigram.left, bigram.right);
            self.spellings[bigram.left] = Some(bigram.merged);
            if let Some(previous) = self.symbols.previous(bigram.left) {
                self.push_joined(vocabulary, word, previous, bigram.left);
            }
            if let Some(next) = self.symbols.next(bigram.left) {
                self.push_joined(vocabulary, word, bigram.left, next);
            }
        }
    }

    fn push_joined(&mut self, vocabulary: &Vocabulary, word: &str, left: usize, right: usize) {
        let start = self.symbols.span(left).start;
        let end = self.symbols.span(right).end;
        let Some(token) = ordinary_token(vocabulary, &word.as_bytes()[start..end]) else {
            return;
        };
        self.queue.push(Bigram {
            rank: token,
            left,
            right,
            size: end - start,
            merged: token,
        });
    }

    /// The surviving symbols in text order: each one's byte range in the word and its spelling.
    ///
    /// Index order is text order: a merge folds a symbol into the one on its left and moves none.
    pub(crate) fn pieces(&self) -> impl Iterator<Item = (Range<usize>, Option<u32>)> + '_ {
        (0..self.symbols.len())
            .filter(|index| self.symbols.length(*index) > 0)
            .map(|index| (self.symbols.span(index), self.spellings[index]))
    }

    fn push_bigram(&mut self, vocabulary: &Vocabulary, left: usize, right: usize) {
        let (Some(left_spelling), Some(right_spelling)) =
            (self.spellings[left], self.spellings[right])
        else {
            return;
        };
        let Some(merge) = vocabulary.merge(left_spelling, right_spelling) else {
            return;
        };
        self.queue.push(Bigram {
            rank: merge.rank,
            left,
            right,
            size: self.symbols.length(left) + self.symbols.length(right),
            merged: merge.merged,
        });
    }
}

/// The ordinary token spelling exactly these bytes: tiktoken's ranks hold the ordinary tokens alone, so a special
/// token's spelling is never joined or taken whole out of text.
fn ordinary_token(vocabulary: &Vocabulary, spelling: &[u8]) -> Option<u32> {
    vocabulary.token_for(spelling).filter(|token| {
        matches!(
            vocabulary.kind(*token),
            Ok(crate::vocabulary::TokenKind::Normal)
        )
    })
}

#[derive(Debug, PartialEq, Eq)]
struct Bigram {
    rank: u32,
    left: usize,
    right: usize,
    size: usize,
    /// The spelling the merge makes, the rule's own and so the same for every equal `rank`, `left`,
    /// `right` and `size`.
    merged: u32,
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // The heap yields its greatest element, and the merge to apply first is the one the model
        // ranks earliest; ties go to the leftmost pair, so the order is the text's and not the
        // heap's.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
            .then_with(|| other.size.cmp(&self.size))
            .then_with(|| other.merged.cmp(&self.merged))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A doubly linked run of byte spans over one word, merged in place: SentencePiece's score merge
/// and [`RankMerge`] both run on it.
pub(crate) struct Symbols {
    starts: Vec<usize>,
    lengths: Vec<usize>,
    previous: Vec<Option<usize>>,
    next: Vec<Option<usize>>,
}

impl Symbols {
    /// One symbol per lead byte, taking each lead byte's declared length without validating it.
    ///
    /// SentencePiece never inspects a codepoint, so a truncated or invalid sequence must survive to
    /// the byte fallback rather than be rejected here.
    pub(crate) fn over_lead_bytes(bytes: &[u8]) -> Self {
        let mut symbols = Self::new();
        let mut offset = 0usize;
        while offset < bytes.len() {
            let length = lead_byte_length(bytes[offset]).min(bytes.len() - offset);
            symbols.push(offset, length);
            offset += length;
        }
        symbols
    }

    fn new() -> Self {
        Self {
            starts: Vec::new(),
            lengths: Vec::new(),
            previous: Vec::new(),
            next: Vec::new(),
        }
    }

    /// One symbol per character of `text`, in place of whatever the run held, its buffers kept.
    fn refill_over_characters(&mut self, text: &str) {
        self.starts.clear();
        self.lengths.clear();
        self.previous.clear();
        self.next.clear();
        for (start, character) in text.char_indices() {
            self.push(start, character.len_utf8());
        }
    }

    fn push(&mut self, start: usize, length: usize) {
        let index = self.starts.len();
        self.starts.push(start);
        self.lengths.push(length);
        self.previous.push(index.checked_sub(1));
        self.next.push(None);
        if index > 0 {
            self.next[index - 1] = Some(index);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.starts.len()
    }

    pub(crate) fn length(&self, index: usize) -> usize {
        self.lengths[index]
    }

    pub(crate) fn previous(&self, index: usize) -> Option<usize> {
        self.previous[index]
    }

    pub(crate) fn next(&self, index: usize) -> Option<usize> {
        self.next[index]
    }

    /// The byte range a symbol spans in its word.
    fn span(&self, index: usize) -> Range<usize> {
        self.starts[index]..self.starts[index] + self.lengths[index]
    }

    pub(crate) fn slice<'a>(&self, bytes: &'a [u8], index: usize) -> &'a [u8] {
        &bytes[self.starts[index]..self.starts[index] + self.lengths[index]]
    }

    /// Folds `right` into `left` and unlinks it.
    pub(crate) fn merge(&mut self, left: usize, right: usize) {
        self.lengths[left] += self.lengths[right];
        self.lengths[right] = 0;
        self.next[left] = self.next[right];
        if let Some(after) = self.next[right] {
            self.previous[after] = Some(left);
        }
    }

    /// The surviving symbols, in text order.
    pub(crate) fn chain(&self) -> Vec<usize> {
        let mut chain = Vec::new();
        let mut cursor = (self.len() > 0).then_some(0usize);
        while let Some(index) = cursor {
            if self.lengths[index] > 0 {
                chain.push(index);
            }
            cursor = self.next[index];
        }
        chain
    }
}

/// How many bytes a UTF-8 lead byte claims, without checking that the claim is honoured.
pub(crate) const fn lead_byte_length(byte: u8) -> usize {
    match byte >> 4 {
        0x0..=0xB => 1,
        0xC | 0xD => 2,
        0xE => 3,
        // The only remaining nibble is 0xF.
        _ => 4,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Flags {
    in_range: bool,
    letter: bool,
    number: bool,
    mark: bool,
    whitespace: bool,
}

fn flags_at(codepoints: &[char], position: usize) -> Flags {
    let Some(codepoint) = codepoints.get(position) else {
        return Flags::default();
    };
    Flags {
        in_range: true,
        letter: class_of(*codepoint).is_some_and(UnicodeClass::is_letter),
        number: class_of(*codepoint) == Some(UnicodeClass::Number),
        mark: class_of(*codepoint) == Some(UnicodeClass::Mark),
        whitespace: is_pre_tokenizer_whitespace(*codepoint),
    }
}

fn at(codepoints: &[char], position: usize) -> Option<char> {
    codepoints.get(position).copied()
}

/// The Qwen pre-tokenizer, as lengths in codepoints.
///
/// The pattern the model's tokenizer declares is
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// and this walks it directly rather than through a regular-expression engine, because the
/// workspace has no regex crate and because alternation order — first match wins, left to right —
/// is the whole of the semantics and is clearer as a sequence of guarded branches.
///
/// With [`QwenPreTokenizer::Qwen2`] a combining mark is not part of a word: the letter run is
/// `\p{L}+` and the punctuation run is `[^\s\p{L}\p{N}]+`. Both patterns take one digit at a time.
fn pre_tokenize_qwen(codepoints: &[char], pre_tokenizer: QwenPreTokenizer) -> Vec<usize> {
    let marks_join_words = pre_tokenizer == QwenPreTokenizer::Qwen35;
    let word = |flags: Flags| flags.letter || (marks_join_words && flags.mark);
    let mut lengths = Vec::new();
    let end = codepoints.len();
    let mut position = 0usize;
    let mut emitted = 0usize;

    while position < end {
        let codepoint = at(codepoints, position);
        let flags = flags_at(codepoints, position);

        // `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
        if codepoint == Some('\'') && position + 1 < end {
            let following = ascii_lowercase(at(codepoints, position + 1));
            if matches!(following, Some('s' | 't' | 'm' | 'd')) {
                position += 2;
                emit(position, &mut emitted, &mut lengths);
                continue;
            }
            if position + 2 < end {
                let after = ascii_lowercase(at(codepoints, position + 2));
                let two = matches!(
                    (following, after),
                    (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))
                );
                if two {
                    position += 3;
                    emit(position, &mut emitted, &mut lengths);
                    continue;
                }
            }
        }

        // `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
        if codepoint != Some('\r') && codepoint != Some('\n') && !flags.number {
            let following = flags_at(codepoints, position + 1);
            if word(flags) || word(following) {
                position += 1;
                while word(flags_at(codepoints, position)) {
                    position += 1;
                }
                emit(position, &mut emitted, &mut lengths);
                continue;
            }
        }

        // `\p{N}` — one digit at a time, which is what makes long numbers split per digit; Llama 3's
        // `\p{N}{1,3}` takes up to three.
        if flags.number {
            position += 1;
            if pre_tokenizer == QwenPreTokenizer::Llama3 {
                let mut taken = 1;
                while taken < 3 && flags_at(codepoints, position).number {
                    position += 1;
                    taken += 1;
                }
            }
            emit(position, &mut emitted, &mut lengths);
            continue;
        }

        // ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
        let mut run = if codepoint == Some(' ') {
            flags_at(codepoints, position + 1)
        } else {
            flags
        };
        if !(run.whitespace || word(run) || run.number) && flags.in_range {
            if codepoint == Some(' ') {
                position += 1;
            }
            while !(run.whitespace || word(run) || run.number) && run.in_range {
                position += 1;
                run = flags_at(codepoints, position);
            }
            while matches!(at(codepoints, position), Some('\r' | '\n')) {
                position += 1;
            }
            emit(position, &mut emitted, &mut lengths);
            continue;
        }

        let mut whitespace_run = 0usize;
        let mut last_line_break = 0usize;
        while flags_at(codepoints, position + whitespace_run).whitespace {
            if matches!(at(codepoints, position + whitespace_run), Some('\r' | '\n')) {
                last_line_break = position + whitespace_run + 1;
            }
            whitespace_run += 1;
        }

        // `\s*[\r\n]+`
        if last_line_break > 0 {
            position = last_line_break;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }

        // `\s+(?!\S)` — a whitespace run keeps its last character for the piece that follows.
        if whitespace_run > 1 && at(codepoints, position + whitespace_run).is_some() {
            position += whitespace_run - 1;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }

        // `\s+`
        if whitespace_run > 0 {
            position += whitespace_run;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }

        position += 1;
        emit(position, &mut emitted, &mut lengths);
    }

    lengths
}

/// **GPT-2's pre-tokenizer**, as lengths in codepoints: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|
/// ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, walked branch by branch in the pattern's order like
/// [`pre_tokenize_qwen`]. The contractions are lower case only (the Qwen pattern's `(?i:...)` does not
/// apply), a letter, number or punctuation run takes one optional leading space, and a whitespace run
/// keeps its last character for the piece that follows.
fn pre_tokenize_gpt2(codepoints: &[char]) -> Vec<usize> {
    let mut lengths = Vec::new();
    let end = codepoints.len();
    let mut position = 0usize;
    let mut emitted = 0usize;
    while position < end {
        let codepoint = at(codepoints, position);
        // `'s|'t|'re|'ve|'m|'ll|'d`
        if codepoint == Some('\'') && position + 1 < end {
            let following = at(codepoints, position + 1);
            if matches!(following, Some('s' | 't' | 'm' | 'd')) {
                position += 2;
                emit(position, &mut emitted, &mut lengths);
                continue;
            }
            if position + 2 < end {
                let after = at(codepoints, position + 2);
                if matches!(
                    (following, after),
                    (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))
                ) {
                    position += 3;
                    emit(position, &mut emitted, &mut lengths);
                    continue;
                }
            }
        }
        // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`: the class of the first character after an optional space
        let lead = usize::from(codepoint == Some(' '));
        let first = flags_at(codepoints, position + lead);
        let letter = |flags: Flags| flags.letter;
        let number = |flags: Flags| flags.number;
        let other =
            |flags: Flags| !(flags.whitespace || flags.letter || flags.number) && flags.in_range;
        let run: Option<fn(Flags) -> bool> = if letter(first) {
            Some(|flags| flags.letter)
        } else if number(first) {
            Some(|flags| flags.number)
        } else if other(first) {
            Some(|flags| !(flags.whitespace || flags.letter || flags.number) && flags.in_range)
        } else {
            None
        };
        if let Some(member) = run {
            position += lead;
            while member(flags_at(codepoints, position)) {
                position += 1;
            }
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        let mut whitespace_run = 0usize;
        while flags_at(codepoints, position + whitespace_run).whitespace {
            whitespace_run += 1;
        }
        // `\s+(?!\S)`
        if whitespace_run > 1 && at(codepoints, position + whitespace_run).is_some() {
            position += whitespace_run - 1;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        // `\s+`
        if whitespace_run > 0 {
            position += whitespace_run;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        position += 1;
        emit(position, &mut emitted, &mut lengths);
    }
    lengths
}

/// **GPT-4o's pre-tokenizer** ([`QwenPreTokenizer::Gpt4o`]), as lengths in codepoints, walked branch by branch in the
/// pattern's order with the backtracking a regular-expression engine does:
///
/// - the first word branch, `P? U* L+ C?` (`P` one character neither a line break, a letter nor a number; `U` a
///   capital, caseless letter or mark; `L` a small, caseless letter or mark; `C` a contraction): with its `P` where the
///   text begins with one, else without; `U*` takes the longest run, and where no `L` follows it gives back to the last
///   character of its run that is also an `L` (the match ends just after it);
/// - the second, `P? U+ L* C?`, the same way round;
/// - a number run of one to three digits; punctuation with one leading space and the line breaks and slashes after it;
///   the whitespace runs as the Qwen pattern takes them.
fn pre_tokenize_cased(codepoints: &[char], pattern: QwenPreTokenizer) -> Vec<usize> {
    let tekken = pattern == QwenPreTokenizer::TekkenNum3;
    let end = codepoints.len();
    let class = |position: usize| codepoints.get(position).and_then(|c| class_of(*c));
    let capital = |position: usize| {
        matches!(
            class(position),
            Some(UnicodeClass::UpperLetter | UnicodeClass::OtherLetter | UnicodeClass::Mark)
        )
    };
    let small = |position: usize| {
        matches!(
            class(position),
            Some(UnicodeClass::LowerLetter | UnicodeClass::OtherLetter | UnicodeClass::Mark)
        )
    };
    let letter = |position: usize| class(position).is_some_and(UnicodeClass::is_letter);
    let number = |position: usize| class(position) == Some(UnicodeClass::Number);
    let line_break = |position: usize| matches!(at(codepoints, position), Some('\r' | '\n'));
    let whitespace =
        |position: usize| at(codepoints, position).is_some_and(is_pre_tokenizer_whitespace);
    // `[^\r\n\p{L}\p{N}]`
    let lead = |position: usize| {
        position < end && !line_break(position) && !letter(position) && !number(position)
    };
    // `U* L+`, from `start`
    let capitals_then_small = |start: usize| {
        let mut capitals = start;
        while capital(capitals) {
            capitals += 1;
        }
        if small(capitals) {
            let mut run = capitals;
            while small(run) {
                run += 1;
            }
            return Some(run);
        }
        (start..capitals)
            .rev()
            .find(|at| small(*at))
            .map(|at| at + 1)
    };
    // `U+ L*`, from `start`
    let capitals_and_small = |start: usize| {
        if !capital(start) {
            return None;
        }
        let mut run = start;
        while capital(run) {
            run += 1;
        }
        while small(run) {
            run += 1;
        }
        Some(run)
    };
    // `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`, its length at `position`
    let contraction = |position: usize| {
        if at(codepoints, position) != Some('\'') {
            return 0;
        }
        let following = ascii_lowercase(at(codepoints, position + 1));
        if matches!(following, Some('s' | 't' | 'm' | 'd')) {
            return 2;
        }
        let after = ascii_lowercase(at(codepoints, position + 2));
        match (following, after) {
            (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => 3,
            _ => 0,
        }
    };
    let mut lengths = Vec::new();
    let mut position = 0usize;
    let mut emitted = 0usize;
    while position < end {
        let with_lead = lead(position);
        let word = [
            &capitals_then_small as &dyn Fn(usize) -> Option<usize>,
            &capitals_and_small,
        ]
        .into_iter()
        .find_map(|branch| {
            with_lead
                .then(|| branch(position + 1))
                .flatten()
                .or_else(|| branch(position))
        });
        if let Some(word_end) = word {
            position = if tekken {
                word_end
            } else {
                word_end + contraction(word_end)
            };
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        // Find the end once. Repeating the right-aligned lookahead at every
        // triple would be quadratic on a long string of numbers.
        if number(position) {
            let start = position;
            while number(position) {
                position += 1;
            }
            let remainder = (position - start) % 3;
            if tekken && remainder != 0 {
                emit(start + remainder, &mut emitted, &mut lengths);
            }
            while position - emitted > 3 {
                emit(emitted + 3, &mut emitted, &mut lengths);
            }
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        let punctuation = |at: usize| at < end && !whitespace(at) && !letter(at) && !number(at);
        let start = position + usize::from(at(codepoints, position) == Some(' '));
        if punctuation(start) {
            position = start;
            while punctuation(position) {
                position += 1;
            }
            while matches!(at(codepoints, position), Some('\r' | '\n' | '/')) {
                position += 1;
            }
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        let mut whitespace_run = 0usize;
        let mut last_line_break = 0usize;
        while whitespace(position + whitespace_run) {
            if line_break(position + whitespace_run) {
                last_line_break = position + whitespace_run + 1;
            }
            whitespace_run += 1;
        }
        // `\s*[\r\n]+`
        if last_line_break > 0 {
            position = last_line_break;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        // `\s+(?!\S)`
        if whitespace_run > 1 && position + whitespace_run < end {
            position += whitespace_run - 1;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        // `\s+`
        if whitespace_run > 0 {
            position += whitespace_run;
            emit(position, &mut emitted, &mut lengths);
            continue;
        }
        position += 1;
        emit(position, &mut emitted, &mut lengths);
    }
    lengths
}

/// Records the piece that ends at `to`, if anything has accumulated since the last one.
fn emit(to: usize, emitted: &mut usize, lengths: &mut Vec<usize>) {
    if to > *emitted {
        lengths.push(to - *emitted);
        *emitted = to;
    }
}

fn ascii_lowercase(codepoint: Option<char>) -> Option<char> {
    codepoint.map(|character| {
        if character.is_ascii_uppercase() {
            character.to_ascii_lowercase()
        } else {
            character
        }
    })
}

#[cfg(test)]
mod pre_tokenizer_tests {
    use super::{QwenPreTokenizer, pre_tokenize_qwen};

    fn pieces(text: &str, pre_tokenizer: QwenPreTokenizer) -> Vec<String> {
        let codepoints: Vec<char> = text.chars().collect();
        let mut start = 0;
        pre_tokenize_qwen(&codepoints, pre_tokenizer)
            .into_iter()
            .map(|length| {
                let piece: String = codepoints[start..start + length].iter().collect();
                start += length;
                piece
            })
            .collect()
    }

    /// **GPT-2's split** (`gpt2` + `olmo`, ADR-0066): lower-case contractions, an optional space before a
    /// letter, number or punctuation run, numbers of any length, and a whitespace run that keeps its last
    /// character for the piece that follows. The cases are the pattern's own (llama.cpp's
    /// `unicode_regex_split_custom_gpt2` walks the same branches).
    #[test]
    fn gpt2_splits_like_its_pattern() {
        use super::pre_tokenize_gpt2;
        let split = |text: &str| -> Vec<String> {
            let codepoints: Vec<char> = text.chars().collect();
            let mut start = 0;
            pre_tokenize_gpt2(&codepoints)
                .into_iter()
                .map(|length| {
                    let piece: String = codepoints[start..start + length].iter().collect();
                    start += length;
                    piece
                })
                .collect()
        };
        assert_eq!(split("Hello world"), ["Hello", " world"]);
        assert_eq!(
            split("don't I'm we'll they've she'd it's"),
            [
                "don", "'t", " I", "'m", " we", "'ll", " they", "'ve", " she", "'d", " it", "'s"
            ]
        );
        // upper-case contractions are not contractions: the quote is punctuation
        assert_eq!(split("IT'S"), ["IT", "'", "S"]);
        // a number run of any length, with its optional leading space
        assert_eq!(split("a 1234567 b"), ["a", " 1234567", " b"]);
        assert_eq!(split("x1234567y"), ["x", "1234567", "y"]);
        // punctuation runs
        assert_eq!(split("hi!! ...ok"), ["hi", "!!", " ...", "ok"]);
        // whitespace: the last space of a run goes with the word after it
        assert_eq!(split("a  b"), ["a", " ", " b"]);
        assert_eq!(split("a   b"), ["a", "  ", " b"]);
        assert_eq!(split("a  "), ["a", "  "]);
        assert_eq!(split("a\n\nb"), ["a", "\n", "\n", "b"]);
        assert_eq!(split(""), Vec::<String>::new());
    }

    /// **Llama 3 takes digits up to three at a time** (`\p{N}{1,3}`); everything else is Qwen 2's
    /// split. "12345 and 7" → "123", "45", " and", " ", "7" under Llama 3; Qwen 2 splits every digit.
    #[test]
    fn llama3_takes_digits_three_at_a_time() {
        assert_eq!(
            pieces("12345 and 7", QwenPreTokenizer::Llama3),
            ["123", "45", " and", " ", "7"]
        );
        assert_eq!(
            pieces("12345 and 7", QwenPreTokenizer::Qwen2),
            ["1", "2", "3", "4", "5", " and", " ", "7"]
        );
        assert_eq!(
            pieces("x1234567y", QwenPreTokenizer::Llama3),
            ["x", "123", "456", "7", "y"]
        );
    }

    /// **The one class the two patterns disagree about** (TF-P02-079): Qwen 3.5 keeps a combining
    /// mark inside its word, Qwen 2 cuts before it and reads it as punctuation.
    #[test]
    fn qwen2_cuts_a_combining_mark_out_of_its_word_and_qwen35_keeps_it() {
        let text = "cafe\u{0301} x";
        assert_eq!(
            pieces(text, QwenPreTokenizer::Qwen35),
            vec!["cafe\u{0301}", " x"]
        );
        assert_eq!(
            pieces(text, QwenPreTokenizer::Qwen2),
            vec!["cafe", "\u{0301}", " x"]
        );
        // A mark before a letter is the optional one-character prefix of the next word in both.
        assert_eq!(
            pieces("\u{0301}ab", QwenPreTokenizer::Qwen2),
            vec!["\u{0301}ab"]
        );
    }

    /// **Both patterns against the upstream regexes on mark-bearing text** (TF-P02-079 review,
    /// LOW-4). The eval set has no combining mark, so this list is what keeps the one class the
    /// two patterns differ on pinned.
    ///
    /// Every expectation was produced outside this code, by Python `regex` 2026.2.28 running
    /// llama.cpp's `LLAMA_VOCAB_PRE_TYPE_QWEN2` and `LLAMA_VOCAB_PRE_TYPE_QWEN35` expressions
    /// (`src/llama-vocab.cpp` at ff067f76) with `regex.findall`. The strings cover:
    /// - nonspacing (Mn), spacing (Mc) and enclosing (Me) marks;
    /// - a mark after a letter, a digit, a space, punctuation, an apostrophe, a no-break space and
    ///   an ideographic space;
    /// - a mark at the start, marks before a line break, and a mark after an emoji.
    #[test]
    fn both_qwen_patterns_match_the_upstream_regexes_on_marks() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            (
                "nai\u{0308}ve cafe\u{0301}s",
                &["nai", "\u{0308}ve", " cafe", "\u{0301}s"],
                &["nai\u{0308}ve", " cafe\u{0301}s"],
            ),
            (
                "\u{0939}\u{093F}\u{0928}\u{094D}\u{0926}\u{0940} \u{0915}\u{0903}",
                &[
                    "\u{0939}",
                    "\u{093F}\u{0928}",
                    "\u{094D}\u{0926}",
                    "\u{0940}",
                    " \u{0915}",
                    "\u{0903}",
                ],
                &[
                    "\u{0939}\u{093F}\u{0928}\u{094D}\u{0926}\u{0940}",
                    " \u{0915}\u{0903}",
                ],
            ),
            (
                "1\u{20DD} 2\u{0301}x",
                &["1", "\u{20DD}", " ", "2", "\u{0301}x"],
                &["1", "\u{20DD}", " ", "2", "\u{0301}x"],
            ),
            (
                "a \u{0301}b",
                &["a", " \u{0301}", "b"],
                &["a", " \u{0301}b"],
            ),
            ("!\u{0301}?", &["!\u{0301}?"], &["!\u{0301}", "?"]),
            (
                "x\u{0301}\u{0308}\n\ny",
                &["x", "\u{0301}\u{0308}\n\n", "y"],
                &["x\u{0301}\u{0308}", "\n\n", "y"],
            ),
            (
                "'\u{0301}s don\u{0301}'t",
                &["'\u{0301}", "s", " don", "\u{0301}'", "t"],
                &["'\u{0301}s", " don\u{0301}", "'t"],
            ),
            (
                "\u{0301}\u{0301} end\u{0301}",
                &["\u{0301}\u{0301}", " end", "\u{0301}"],
                &["\u{0301}\u{0301}", " end\u{0301}"],
            ),
            (
                "\u{00A0}\u{0301}a\u{3000}b\u{0308}",
                &["\u{00A0}", "\u{0301}a", "\u{3000}b", "\u{0308}"],
                &["\u{00A0}\u{0301}a", "\u{3000}b\u{0308}"],
            ),
            (
                "Za\u{0301}z\u{0307}o\u{0301}\u{0142}c\u{0301} \u{1F44D}\u{0301}",
                &[
                    "Za",
                    "\u{0301}z",
                    "\u{0307}o",
                    "\u{0301}\u{0142}c",
                    "\u{0301}",
                    " \u{1F44D}\u{0301}",
                ],
                &[
                    "Za\u{0301}z\u{0307}o\u{0301}\u{0142}c\u{0301}",
                    " \u{1F44D}",
                    "\u{0301}",
                ],
            ),
        ];
        for (text, qwen2, qwen35) in cases {
            assert_eq!(
                pieces(text, QwenPreTokenizer::Qwen2),
                *qwen2,
                "qwen2 on {text:?}"
            );
            assert_eq!(
                pieces(text, QwenPreTokenizer::Qwen35),
                *qwen35,
                "qwen35 on {text:?}"
            );
        }
    }

    /// Everything else is one pattern: contractions, one digit at a time, line breaks and the
    /// whitespace that keeps its last character for the following piece.
    #[test]
    fn the_two_qwen_patterns_agree_where_no_mark_is_involved() {
        let text = "Don't  stop: 123 Zażółć!\n\nok";
        let expected = vec![
            "Don",
            "'t",
            " ",
            " stop",
            ":",
            " ",
            "1",
            "2",
            "3",
            " Zażółć",
            "!\n\n",
            "ok",
        ];
        assert_eq!(pieces(text, QwenPreTokenizer::Qwen2), expected);
        assert_eq!(pieces(text, QwenPreTokenizer::Qwen35), expected);
    }
}
