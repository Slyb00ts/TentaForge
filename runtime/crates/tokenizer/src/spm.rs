// =============================================================================
// File: spm.rs
// Description: SentencePiece encoding: merge the best-scoring adjacent pair until none is left.
// Example: spm::encode(&vocabulary, b"\xe2\x96\x81Ala", &mut tokens)
// =============================================================================

//! SentencePiece merges by *score*, not by rank: every adjacent pair that spells a token is a
//! candidate, and the highest-scoring one wins. That is the whole algorithm, and it runs over raw
//! bytes — a byte that is not valid UTF-8 is not an error here, it is a symbol that ends up in the
//! byte fallback like any other.
//!
//! The one piece that is easy to miss is `resegment`: after the merges settle, a symbol that spells
//! no token is split back into the two symbols it was merged from, recursively, and only a symbol
//! that was never merged is spelled out byte by byte. Skipping that step turns a rare word into a
//! run of single bytes instead of the subwords the model was trained on.

use crate::bpe::Symbols;
use crate::error::TokenizerError;
use crate::vocabulary::Vocabulary;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// The space stand-in SentencePiece writes into its vocabulary, U+2581 LOWER ONE EIGHTH BLOCK.
pub(crate) const ESCAPED_SPACE: &[u8] = "\u{2581}".as_bytes();

/// Encodes one raw-text fragment, appending its tokens.
///
/// `text` is already escaped: spaces have become [`ESCAPED_SPACE`] and the leading space, if the
/// model asks for one, is already there.
pub(crate) fn encode(
    vocabulary: &Vocabulary,
    text: &[u8],
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    let mut symbols = Symbols::over_lead_bytes(text);
    let mut candidates = Candidates {
        queue: BinaryHeap::new(),
        origin: HashMap::new(),
    };

    for index in 1..symbols.len() {
        push_bigram(
            vocabulary,
            &symbols,
            text,
            index - 1,
            index,
            &mut candidates,
        );
    }

    while let Some(bigram) = candidates.queue.pop() {
        if symbols.length(bigram.left) == 0 || symbols.length(bigram.right) == 0 {
            continue;
        }
        if symbols.length(bigram.left) + symbols.length(bigram.right) != bigram.size {
            continue;
        }
        symbols.merge(bigram.left, bigram.right);
        if let Some(previous) = symbols.previous(bigram.left) {
            push_bigram(
                vocabulary,
                &symbols,
                text,
                previous,
                bigram.left,
                &mut candidates,
            );
        }
        if let Some(next) = symbols.next(bigram.left) {
            push_bigram(
                vocabulary,
                &symbols,
                text,
                bigram.left,
                next,
                &mut candidates,
            );
        }
    }

    for index in symbols.chain() {
        resegment(
            vocabulary,
            &symbols,
            text,
            index,
            &candidates.origin,
            output,
        )?;
    }
    Ok(())
}

/// Emits a symbol, splitting it back into the pair it was merged from when it spells no token.
///
/// Written with an explicit stack rather than recursion: the depth is the number of merges that
/// built the symbol, which a caller controls by the length of the text, and a caller must not be
/// able to choose the stack depth.
fn resegment(
    vocabulary: &Vocabulary,
    symbols: &Symbols,
    text: &[u8],
    index: usize,
    origin: &HashMap<Vec<u8>, (usize, usize)>,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    let mut stack = vec![index];
    while let Some(current) = stack.pop() {
        let piece = symbols.slice(text, current);
        if let Some(token) = vocabulary.token_for(piece) {
            output.push(token);
            continue;
        }
        if let Some((left, right)) = origin.get(piece) {
            stack.push(*right);
            stack.push(*left);
            continue;
        }
        for byte in piece {
            let token = vocabulary
                .byte_fallback(*byte)
                .ok_or(TokenizerError::ByteWithoutFallback(*byte))?;
            output.push(token);
        }
    }
    Ok(())
}

/// The pending merges and, for each text they would produce, the pair that produced it.
///
/// The two travel together because they are written together: a candidate that is never queued is
/// a text that `resegment` must not split, and keeping them in one place is what stops the two from
/// drifting apart.
struct Candidates {
    queue: BinaryHeap<Bigram>,
    origin: HashMap<Vec<u8>, (usize, usize)>,
}

fn push_bigram(
    vocabulary: &Vocabulary,
    symbols: &Symbols,
    text: &[u8],
    left: usize,
    right: usize,
    candidates: &mut Candidates,
) {
    let mut merged = Vec::with_capacity(symbols.length(left) + symbols.length(right));
    merged.extend_from_slice(symbols.slice(text, left));
    merged.extend_from_slice(symbols.slice(text, right));
    let Some(token) = vocabulary.token_for(&merged) else {
        return;
    };
    let Some(score) = vocabulary.score(token) else {
        return;
    };
    candidates.queue.push(Bigram {
        score,
        left,
        right,
        size: merged.len(),
    });
    // The latest pair that spelled this text is the one it splits back into, which is what makes
    // `resegment` walk the merges that actually happened rather than an earlier candidate.
    candidates.origin.insert(merged, (left, right));
}

#[derive(Debug, PartialEq)]
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}

impl Eq for Bigram {}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // The heap yields its greatest element, and the merge to apply first is the highest-scoring
        // one; ties go to the leftmost pair. The comparison is written out rather than deferred to
        // `f32::total_cmp` because that orders -0.0 below 0.0 while the model's own merge order
        // treats them as one score. NaN cannot reach here: `Vocabulary::build` refuses it.
        if self.score < other.score {
            return Ordering::Less;
        }
        if self.score > other.score {
            return Ordering::Greater;
        }
        other
            .left
            .cmp(&self.left)
            .then_with(|| other.right.cmp(&self.right))
            .then_with(|| other.size.cmp(&self.size))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Replaces every space with [`ESCAPED_SPACE`], which is how SentencePiece writes one.
pub(crate) fn escape_spaces(text: &[u8]) -> Vec<u8> {
    let mut escaped = Vec::with_capacity(text.len());
    for byte in text {
        if *byte == b' ' {
            escaped.extend_from_slice(ESCAPED_SPACE);
        } else {
            escaped.push(*byte);
        }
    }
    escaped
}

/// Replaces every [`ESCAPED_SPACE`] with a space, which is how a piece reads back as text.
pub(crate) fn unescape_spaces(piece: &[u8]) -> Vec<u8> {
    let mut text = Vec::with_capacity(piece.len());
    let mut offset = 0usize;
    while offset < piece.len() {
        if piece[offset..].starts_with(ESCAPED_SPACE) {
            text.push(b' ');
            offset += ESCAPED_SPACE.len();
        } else {
            text.push(piece[offset]);
            offset += 1;
        }
    }
    text
}
