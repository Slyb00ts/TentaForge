// =============================================================================
// File: detokenize.rs
// Description: Streaming text that is never taken back: UTF-8 across token boundaries, byte
//              fallback, and a suffix held while it could still start a stop string.
// Example: let text = detokenizer.push(token, piece)?;
// =============================================================================

//! Chapter 38.1 step 21 emits text as it is produced. The card's constraint is the one that makes
//! it hard: **text once emitted is not withdrawn**. A transport can repeat a fragment; it cannot
//! unsay one.
//!
//! Three things can make a naive detokenizer say something it would want back.
//!
//! **A multi-byte character split across two tokens.** Half of `ż` is not a character, and emitting
//! a replacement for it and the real character afterwards emits two things where there was one.
//! Incomplete bytes stay in [`StreamingDetokenizer`]'s pending buffer until they complete.
//!
//! **Byte fallback.** A tokenizer that has no piece for a byte emits `<0xC5>`. Those are bytes, not
//! text, and they combine with their neighbours — so they go through the same buffer rather than
//! being rendered.
//!
//! **A suffix that might be the start of a stop string.** With `\n\nUser:` as a stop string, a token
//! ending in `\n\nUs` cannot be emitted: the next token decides whether it is text or the beginning
//! of the end. It is held, and the token after resolves it.
//!
//! What comes back from [`StreamingDetokenizer::push`] is therefore only text that no later token
//! can change. Everything else waits.

use crate::error::{StepCommitRefusal, StepCommitResult};
use std::fmt;
use tenta_core_types::{first_marker_match, held_suffix_offset};

/// What one token contributes to the stream.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenPiece {
    /// A piece that is already text.
    Text(String),
    /// One raw byte, from a `<0xNN>` byte-fallback piece. Not text until its neighbours arrive.
    Byte(u8),
    /// A token's raw bytes, verbatim, however many of them there are.
    ///
    /// **The shape a byte-level BPE vocabulary needs, and the reason this crate holds the UTF-8
    /// boundary rule once instead of three times.** A SentencePiece vocabulary spells every token
    /// as text or as exactly one `<0xNN>` byte, so [`Self::Text`] and [`Self::Byte`] cover it. A
    /// byte-level vocabulary does not: **816 of `qwen38-27b`'s 248 320 tokens spell two or three
    /// bytes that are the beginning of a character and nothing else** — `e2 80` is the prefix of an
    /// em dash, `20 f0 9f` is a space followed by the first two bytes of an emoji. Neither is text
    /// and neither is one byte.
    ///
    /// Before this variant existed there was no way to hand those bytes to
    /// [`StreamingDetokenizer`], which already buffers exactly them, so
    /// `tenta-serving` grew a second buffer of its own to hold them before the flow saw them
    /// (`evidence/TF-P02-CORRECTNESS/` finding C-1, and the duplicate it created). The bytes go
    /// into [`StreamingDetokenizer::push`]'s pending buffer exactly as a [`Self::Byte`] does, only
    /// `n` at a time, and nothing else about the stream changes.
    ///
    /// It is **not** a replacement for [`Self::Byte`]. A `<0xNN>` byte-fallback entry is a
    /// vocabulary spelling that [`Self::parse`] recognises; this variant is a backend handing over
    /// the bytes a token *is*. Collapsing the two would lose the distinction between a vocabulary
    /// that spells bytes and one that is written in them.
    Bytes(Vec<u8>),
}

impl TokenPiece {
    /// Reads a vocabulary entry, recognising the byte-fallback spelling.
    ///
    /// `<0xNN>` is a byte and not the five characters that spell it. A vocabulary entry that looks
    /// like one and is not valid hexadecimal is refused rather than emitted as text: guessing
    /// which of the two it is, is exactly the decision that produces mojibake.
    pub fn parse(entry: &str) -> StepCommitResult<Self> {
        let Some(digits) = entry
            .strip_prefix("<0x")
            .and_then(|rest| rest.strip_suffix('>'))
        else {
            return Ok(Self::Text(entry.to_owned()));
        };
        if digits.len() != 2 {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "spells a byte-fallback piece with the wrong number of digits",
            });
        }
        u8::from_str_radix(digits, 16).map(Self::Byte).map_err(|_| {
            StepCommitRefusal::BackendAnswerRefused {
                reason: "spells a byte-fallback piece that is not hexadecimal",
            }
        })
    }

    /// The bytes this piece contributes.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Text(text) => text.as_bytes().to_vec(),
            Self::Byte(byte) => vec![*byte],
            Self::Bytes(bytes) => bytes.clone(),
        }
    }
}

impl fmt::Display for TokenPiece {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(text) => formatter.write_str(text),
            Self::Byte(byte) => write!(formatter, "<0x{byte:02X}>"),
            // Every byte in the same spelling one byte gets, and never as text: a two-byte prefix
            // rendered as characters would be the mojibake `parse` refuses to guess at.
            Self::Bytes(bytes) => {
                for byte in bytes {
                    write!(formatter, "<0x{byte:02X}>")?;
                }
                Ok(())
            }
        }
    }
}

/// Why the stream stopped.
///
/// Chapter 21.1 lists what a request runtime supports as part of the generation contract: *stop
/// tokens and stop strings*, *max tokens*, *max time* and *cancellation*. Counted out, that is six
/// conditions, because "stop tokens" covers both the model's own end-of-sequence token and the
/// tokens a request configured, and they are not the same event — one is the model saying it has
/// finished and the other is the caller saying where to cut.
///
/// All six are here and every one of them is written by [`crate::RequestFlow::decode_step`]. A
/// variant nothing on a path constructs would be a reason that cannot be reported, which is the
/// same gap as not having it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    /// A stop string appeared. The text up to it was emitted; the string itself and anything after
    /// it was not.
    StopString(String),
    /// The model produced its end-of-sequence token.
    EndOfSequence,
    /// The request produced a token it had configured as a stop token.
    ///
    /// Distinct from [`Self::EndOfSequence`] on purpose: the model did not end the sequence, the
    /// request did. A client that asked to stop at a role marker needs to know which of the two
    /// happened, because only one of them means the model had nothing more to say.
    StopToken { token: u32 },
    /// The request's token budget ran out.
    TokenBudget,
    /// The request's wall-clock budget ran out.
    ///
    /// Seconds, because the only time source the runtime will decide against is
    /// `tenta_core_types::SecureClock` and that is what it answers in. There is no fallback to the
    /// process clock, here or anywhere else.
    TimeBudget {
        elapsed_seconds: u64,
        budget_seconds: u64,
    },
    /// The caller cancelled.
    Cancelled,
}

impl StopReason {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::StopString(_) => "a stop string",
            Self::EndOfSequence => "the end-of-sequence token",
            Self::StopToken { .. } => "a configured stop token",
            Self::TokenBudget => "the token budget",
            Self::TimeBudget { .. } => "the time budget",
            Self::Cancelled => "a cancellation",
        }
    }

    /// Whether the answer came to its end, the model's own or one the request named, where a budget and a cancellation cut
    /// it.
    #[must_use]
    pub const fn is_an_end(&self) -> bool {
        matches!(
            self,
            Self::StopString(_) | Self::EndOfSequence | Self::StopToken { .. }
        )
    }
}

impl fmt::Display for StopReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The detokenizer of one request's stream.
#[derive(Clone, Debug)]
pub struct StreamingDetokenizer {
    stop_strings: Vec<String>,
    /// Bytes that are not yet a whole character.
    pending: Vec<u8>,
    /// Decoded text that might still turn out to be the start of a stop string.
    held: String,
    /// Everything handed out, in order. Nothing ever leaves it.
    emitted: String,
    stopped: Option<StopReason>,
}

impl StreamingDetokenizer {
    /// A detokenizer holding back for these stop strings.
    ///
    /// An empty stop string is refused: every position is its prefix, so nothing could ever be
    /// emitted, and a detokenizer that emits nothing is not a detokenizer that is very careful.
    pub fn new(stop_strings: Vec<String>) -> StepCommitResult<Self> {
        if stop_strings.iter().any(String::is_empty) {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "stop",
                reason: "holds an empty stop string, which every position begins",
            });
        }
        Ok(Self {
            stop_strings,
            pending: Vec::new(),
            held: String::new(),
            emitted: String::new(),
            stopped: None,
        })
    }

    /// Adds one committed token's piece and returns the text that is now safe to emit.
    ///
    /// "Safe" means no later token can change it: it is whole UTF-8, and no suffix of it could be
    /// the beginning of a stop string. An empty answer is an ordinary answer over a byte-level
    /// vocabulary — the piece carried the beginning of a character and the rest has not arrived —
    /// and `ADR-0004` point 3 note 1 names that state: a committed step after which the detokenizer
    /// released nothing produces no inter-token-latency sample, and the request continues.
    ///
    /// `token` is the identifier of the token the piece came from; the text does not depend on it.
    pub fn push(&mut self, token: u32, piece: &TokenPiece) -> StepCommitResult<String> {
        let _ = token;
        if self.stopped.is_some() {
            return Ok(String::new());
        }
        self.pending.extend_from_slice(&piece.bytes());
        self.drain_pending();
        Ok(self.take_safe_prefix())
    }

    /// Ends the stream and returns whatever was being held back.
    ///
    /// A held suffix that never became a stop string is text, and at the end of the stream there is
    /// no later token that could make it anything else. **Bytes still held incomplete become U+FFFD**
    /// (the owner's decision of 2026-11-20, evidence/TF-P02-024/streaming-detokenization-amendment-2026-11-20.md):
    /// one replacement for the truncated sequence, as `String::from_utf8_lossy` gives it; the token
    /// ids that spelled the bytes stay exact in the answer. **The flushed tail is searched for a stop
    /// string like every other text** (the review of c76ad04ce): a stop string the replacement
    /// completes ends the text before it, with the stop string as the reason.
    pub fn finish(&mut self, reason: StopReason) -> StepCommitResult<String> {
        if self.stopped.is_some() {
            return Ok(String::new());
        }
        let unfinished = std::mem::take(&mut self.pending);
        self.held.push_str(&String::from_utf8_lossy(&unfinished));
        if let Some((at, matched)) = self.first_stop_match() {
            let safe = self.held.get(..at).unwrap_or_default().to_owned();
            self.held.clear();
            self.emitted.push_str(&safe);
            // the text ends before the stop string either way; a cancel keeps its own reason (the review of
            // 8318515df, its Low 5), and both budget ends, the token's and the wall clock's, take the stop string's
            // (one rule for both, the review of 00a63877a, its Low 2)
            self.stopped = Some(match reason {
                StopReason::Cancelled => reason,
                _ => StopReason::StopString(matched),
            });
            return Ok(safe);
        }
        self.stopped = Some(reason);
        let tail = std::mem::take(&mut self.held);
        self.emitted.push_str(&tail);
        Ok(tail)
    }

    /// Everything emitted so far, in order.
    #[must_use]
    pub fn emitted(&self) -> &str {
        &self.emitted
    }

    /// **The text [`Self::finish`] would give out for `reason`**, without finishing: what a flush would carry (empty
    /// where nothing is held, and where a stop string the flushed text completes cuts it all away).
    pub fn tail_for(&self, reason: StopReason) -> StepCommitResult<String> {
        self.clone().finish(reason)
    }

    /// Text decoded and held back because it could still begin a stop string.
    #[must_use]
    pub fn held(&self) -> &str {
        &self.held
    }

    /// Bytes that are not yet a whole character.
    #[must_use]
    pub fn incomplete_bytes(&self) -> usize {
        self.unfinished_bytes().len()
    }

    /// The bytes that are not yet a whole character, in the order they arrived.
    ///
    /// The bytes themselves and not their count, because at the end of a run they are the answer:
    /// a generation stopped by its token budget in the middle of an emoji produced those bytes, and
    /// the client is handed them rather than being told how many were lost. Empty is the ordinary
    /// answer and means the stream is standing on a character boundary.
    ///
    /// Bounded without a limit having to be written: a UTF-8 sequence waits on at most three more
    /// bytes, so a fourth byte either completes a character or makes the sequence ill-formed, which
    /// [`Self::push`] replaces — it is never growth. Empty once the stream has finished: [`Self::finish`]
    /// replaces what was still held.
    #[must_use]
    pub fn unfinished_bytes(&self) -> &[u8] {
        &self.pending
    }

    /// Why the stream stopped, if it has.
    #[must_use]
    pub const fn stopped(&self) -> Option<&StopReason> {
        self.stopped.as_ref()
    }

    /// Moves whole characters out of `pending` and into `held`, each ill-formed subpart replaced.
    ///
    /// **Substitution of maximal subparts** (the Unicode Standard's recommended practice, chapter 3, U+FFFD
    /// substitution): every maximal subpart of an ill-formed sequence becomes one U+FFFD, which is what
    /// `String::from_utf8_lossy` and Python's `errors="replace"` (vLLM's decode) produce, so the text equals
    /// theirs on the same bytes; `std::str::from_utf8`'s `error_len` is exactly that subpart's length. A
    /// sequence that is merely incomplete at the end (`error_len` none) is held for the next token, the
    /// normal case over a byte-level vocabulary. Until the owner's decision of 2026-11-20 an ill-formed
    /// sequence refused the request (`HeldBytesCannotBecomeText`, deleted); the amendment is
    /// evidence/TF-P02-024/streaming-detokenization-amendment-2026-11-20.md.
    fn drain_pending(&mut self) {
        let mut at = 0;
        while let Some(rest) = self.pending.get(at..) {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.held.push_str(text);
                    at = self.pending.len();
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    // a prefix `from_utf8` itself declared valid
                    self.held.push_str(
                        rest.get(..valid)
                            .and_then(|head| std::str::from_utf8(head).ok())
                            .unwrap_or_default(),
                    );
                    at += valid;
                    match error.error_len() {
                        Some(subpart) => {
                            self.held.push(char::REPLACEMENT_CHARACTER);
                            at += subpart;
                        }
                        None => break,
                    }
                }
            }
        }
        self.pending.drain(..at);
    }

    /// Splits `held` into what can be emitted now and what must wait.
    fn take_safe_prefix(&mut self) -> String {
        // A whole stop string: everything before it is text, and the flow stops.
        if let Some((at, matched)) = self.first_stop_match() {
            let safe = self.held.get(..at).unwrap_or_default().to_owned();
            self.held.clear();
            // the bytes still incomplete came after the stop string: they are not the answer's (the review of
            // c76ad04ce: they reached the wire's unfinished bytes)
            self.pending.clear();
            self.emitted.push_str(&safe);
            self.stopped = Some(StopReason::StopString(matched));
            return safe;
        }
        let hold_from = self.longest_stop_prefix_suffix();
        let Some(safe) = self.held.get(..hold_from) else {
            return String::new();
        };
        let safe = safe.to_owned();
        self.held.drain(..hold_from);
        self.emitted.push_str(&safe);
        safe
    }

    /// The earliest whole stop string in the held text, if any.
    ///
    /// The search itself is [`tenta_core_types::first_marker_match`], which is where the rule lives
    /// now: `tenta_serving`'s reasoning splitter holds text back for exactly the same reason, and
    /// two copies of "a marker may straddle a boundary" is the shape that already went wrong once
    /// with the UTF-8 boundary rule.
    fn first_stop_match(&self) -> Option<(usize, String)> {
        first_marker_match(&self.held, &self.stop_strings)
            .and_then(|(at, index)| self.stop_strings.get(index).map(|stop| (at, stop.clone())))
    }

    /// The byte offset from which the held text must wait.
    ///
    /// It is the start of the longest suffix that is a proper prefix of some stop string. With no
    /// such suffix it is the whole length, and everything is emitted. The rule is
    /// [`tenta_core_types::held_suffix_offset`].
    fn longest_stop_prefix_suffix(&self) -> usize {
        held_suffix_offset(&self.held, &self.stop_strings)
    }
}
